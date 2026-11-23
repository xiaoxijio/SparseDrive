"""Export and verify two LQ560 graphs surrounding S7 CPU indexed OCC pooling."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mmdet.datasets import build_dataset
from onnxsim import simplify
from torch import nn

from projects.mmdet3d_plugin.models.ep1.deployment import (
    INPUT_NAMES, OUTPUT_NAMES, RuntimeDetectionDeployment, history_is_valid)
from projects.mmdet3d_plugin.models.ep1.flashocc import IndexedLSSViewTransform
from tools.ep1_common import load_model, make_export_inputs, sample_to_device
from tools.export_ep1_npu import align_cache_rows
from tools.s7_occ_pool import pool_prediction
from tools.s6_sampling_layout import aggregate_in_sampling_layout, move_sampling_mask

FRONT_INPUTS = ['img', 'projection_mat'] + INPUT_NAMES[1:]
FRONT_OUTPUTS = OUTPUT_NAMES[:3] + ['occ_depth_context'] + OUTPUT_NAMES[4:]


class DepthPrediction(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.depth_net = network

    def forward(self, feature, matrix):
        return self.depth_net(feature.float())


class Front(RuntimeDetectionDeployment):
    def __init__(self, model, image_wh):
        super().__init__(model, image_wh)
        self.model.occ_branch = DepthPrediction(self.model.occ_branch.view_transform.depth_net)

    def forward(self, img, projection_mat, *history):
        self.model.head.det_head.anchor_encoder.first = True
        return self.model.forward_export(img, projection_mat, self.image_wh, None, *history)


class OccDecoder(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.encoder = branch.bev_encoder
        self.head = branch.occ_head

    def forward(self, occ_bev):
        return self.head(self.encoder(occ_bev))


def export_module(module, args, path, inputs, outputs, front=False):
    torch.onnx.export(module, args, str(path), input_names=inputs,
                      output_names=outputs, opset_version=16)
    graph = onnx.load(str(path))
    for node in graph.graph.node:
        if node.op_type == 'Resize' and any(a.name == 'mode' and a.s == b'linear' for a in node.attribute):
            for attr in node.attribute:
                if attr.name == 'coordinate_transformation_mode' and attr.s == b'half_pixel':
                    attr.s = b'pytorch_half_pixel'
    graph, success = simplify(graph)
    if not success:
        raise RuntimeError(f'onnxsim validation failed for {path}')
    if front:
        graph, masks = move_sampling_mask(graph)
        graph, blocks = aggregate_in_sampling_layout(graph)
        if len(masks) != 4 or blocks != 4:
            raise RuntimeError(f'Expected four detection blocks, rewrote {blocks}')
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def write_frame(root, frame, names, arrays):
    folder = root / f'{frame:04d}'
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, value in zip(names, arrays):
        path = folder / f'{name}.bin'
        value.astype(np.float32, copy=False).tofile(path)
        paths.append(str(path))
    return ' '.join(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/ep1/s7_det_occ_decoder4_fpn3_indexpool.py')
    parser.add_argument('--checkpoint', default='ckpt/s7.pth')
    parser.add_argument('--output', type=Path, default=Path('onnx/s7'))
    parser.add_argument('--frames', type=int, default=4)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('Use at least two consecutive frames')
    torch.set_num_threads(4)
    cfg, model = load_model(args.config, args.checkpoint, device='cpu', export_checkpoint=True)
    model.eval()
    pool = model.occ_branch.view_transform
    if not isinstance(pool, IndexedLSSViewTransform):
        raise ValueError('Expected an S7 indexed LSS checkpoint/config')
    dataset = build_dataset(cfg.data.val)
    sample = sample_to_device(dataset, 0, -1)
    original = make_export_inputs(model, sample)
    front = Front(model, original[2]).eval()
    tail = OccDecoder(model.occ_branch).eval()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    front_path, occ_path = (output / f's7_{part}.onnx' for part in ('front', 'occ'))
    with torch.no_grad():
        example = (original[0], original[1], *original[4:-1], original[-1].float())
        export_module(front, example, front_path, FRONT_INPUTS, FRONT_OUTPUTS, front=True)
        sample_prediction = front(*example)[3]
        bev = pool.pool_prediction(sample_prediction, original[3])
        export_module(tail, (bev,), occ_path, ['occ_bev'], ['occ_logits'])
    x, y, z = (pool.grid_config[axis] for axis in ('x', 'y', 'z'))
    geometry = dict(frustum=pool.frustum.numpy(),
                    bounds=np.array([x[0], x[2], y[0], y[2], z[0], z[1]], dtype=np.float32),
                    bev_shape=np.array([pool.ny, pool.nx]))
    np.savez(output/'host_geometry.npz', **geometry, prediction_shape=sample_prediction.shape)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    front_ort, tail_ort = [ort.InferenceSession(str(p), options, providers=['CPUExecutionProvider'])
                          for p in (front_path, occ_path)]
    rows_front, rows_occ = [], []
    report = [f'Checkpoint: {args.checkpoint}']
    previous = cache = None
    with torch.no_grad():
        for frame in range(args.frames):
            data = sample_to_device(dataset, frame, -1)
            source = list(make_export_inputs(model, data))
            if not torch.equal(source[2], original[2]):
                raise ValueError('image_wh differs from the export dimensions')
            meta = data['img_metas'][0]
            if previous and history_is_valid(float(meta['timestamp'] - previous['timestamp']),
                                             previous['scene_token'], meta['scene_token']):
                source[4:7] = [torch.from_numpy(x) for x in cache]
                source[7] = torch.from_numpy(np.asarray(meta['T_global_inv'] @ previous['T_global'],
                                                       dtype=np.float32)[None])
                source[8] = torch.tensor([float(meta['timestamp'] - previous['timestamp'])])
                source[9] = torch.ones_like(source[9])
            previous = meta
            values = [source[0], source[1], *source[4:-1], source[9].float()]
            predicted = front_ort.run(None, dict(zip(FRONT_INPUTS, [x.numpy() for x in values])))
            cache = predicted[4:]
            bev = pool_prediction(predicted[3], source[3].numpy(), **geometry)
            torch_bev = pool.pool_prediction(torch.from_numpy(predicted[3]), source[3]).numpy()
            np.testing.assert_allclose(bev, torch_bev, rtol=3e-3, atol=3e-3)
            logits = tail_ort.run(None, {'occ_bev': bev})[0]
            reference = [x.numpy() for x in model.forward_export(*source)]
            observed = align_cache_rows(reference, predicted[:3] + [logits] + predicted[4:])
            for expected, actual in zip(reference, observed):
                np.testing.assert_allclose(actual, expected, rtol=.003, atol=.003)
            occ_diff = int(np.count_nonzero(reference[3].argmax(-1) != logits.argmax(-1)))
            row = (f'frame={frame} history_valid={source[9].item()} '
                   f'max_occ_logit_error={np.max(abs(reference[3]-logits)):.8g} class_changes={occ_diff}')
            report.append(row)
            print(row, flush=True)
            rows_front.append(write_frame(output/'calibration/front', frame, FRONT_INPUTS,
                                          [x.numpy() for x in values]))
            rows_occ.append(write_frame(output/'calibration/occ', frame, ['occ_bev'], [bev]))
    for part, rows in [('front', rows_front), ('occ', rows_occ)]:
        (output/f'calibration/{part}/dataset.txt').write_text('\n'.join(rows) + '\n')
    (output/'validation.txt').write_text('\n'.join(report) + '\nvalidation_passed=True\n')


if __name__ == '__main__':
    main()

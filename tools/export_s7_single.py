"""Export S7 as one ONNX with runtime camera projection and OCC indices."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mmdet.datasets import build_dataset
from torch import nn

from projects.mmdet3d_plugin.models.ep1.deployment import (
    OUTPUT_NAMES, RuntimeDetectionDeployment, history_is_valid)
from projects.mmdet3d_plugin.models.ep1.flashocc import IndexedLSSViewTransform
from tools.ep1_common import load_model, make_export_inputs, sample_to_device
from tools.export_ep1_npu import align_cache_rows
from tools.export_s7_npu import FRONT_INPUTS, export_module, write_frame
from tools.s7_runtime_indices import pack_indices

# Rounded up from the observed per-frame nuScenes distribution. Overflow is
# rejected explicitly. Capacities are export settings, not learned parameters.
DEFAULT_BUCKETS = [(8, 3600), (16, 3000), (32, 800), (64, 320), (128, 112),
                   (256, 40), (512, 8), (1024, 2)]


class OnnxIndexedOcc(nn.Module):
    def __init__(self, branch, buckets):
        super().__init__()
        view = branch.view_transform
        self.depth_net, self.encoder, self.head = view.depth_net, branch.bev_encoder, branch.occ_head
        self.depth_bins, self.channels = view.num_depth, view.out_channels
        self.ny, self.nx = view.ny, view.nx
        self.buckets = buckets

    def forward(self, feature, indices):
        prediction = self.depth_net(feature.float())
        depth = prediction[:, :self.depth_bins].softmax(1).reshape(-1)
        depth = torch.cat((depth, depth.new_zeros(1)))
        context = prediction[:, self.depth_bins:].permute(0, 2, 3, 1).reshape(-1, self.channels)
        sums = [context.new_zeros(1, self.channels)]
        for index, (width, rows) in enumerate(self.buckets):
            weights = torch.index_select(depth, 0, indices[2*index])
            features = torch.index_select(context, 0, indices[2*index+1])
            sums.append((features * weights[:, None]).reshape(rows, width, self.channels).sum(1))
        ordered = torch.index_select(torch.cat(sums), 0, indices[-1])
        bev = ordered.reshape(1, self.ny, self.nx, self.channels).permute(0, 3, 1, 2)
        return self.head(self.encoder(bev))


class Single(RuntimeDetectionDeployment):
    def __init__(self, model, image_wh, buckets):
        super().__init__(model, image_wh)
        self.model.occ_branch = OnnxIndexedOcc(self.model.occ_branch, buckets)

    def forward(self, img, projection_mat, *rest):
        history, indices = rest[:6], rest[6:]
        self.model.head.det_head.anchor_encoder.first = True
        det, boxes, quality, occ, *cache = self.model.forward_export(
            img, projection_mat, self.image_wh, indices, *history)
        return det, boxes, quality, occ, *cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/ep1/s7_det_occ_decoder4_fpn3_indexpool.py')
    parser.add_argument('--checkpoint', default='ckpt/s7.pth')
    parser.add_argument('--output', type=Path, default=Path('onnx/s7_single'))
    parser.add_argument('--frames', type=int, default=4)
    parser.add_argument('--buckets', type=Path, help='Optional JSON list of [width, row capacity] pairs')
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('Expected at least two frames')
    buckets = json.loads(args.buckets.read_text()) if args.buckets else DEFAULT_BUCKETS
    if not buckets or any(w <= 0 or r <= 0 or w*r > 65535 for w,r in buckets):
        parser.error('Each bucket requires positive dimensions and at most 65535 slots')
    torch.set_num_threads(4)
    cfg, model = load_model(args.config, args.checkpoint, device='cpu', export_checkpoint=True)
    model.eval()
    view = model.occ_branch.view_transform
    if not isinstance(view, IndexedLSSViewTransform):
        raise ValueError('Expected S7 IndexedLSSViewTransform')
    dataset = build_dataset(cfg.data.val)
    sample = sample_to_device(dataset, 0, -1)
    prepared = make_export_inputs(model, sample)
    frustum = view.frustum.numpy()
    x,y,z = (view.grid_config[k] for k in ('x','y','z'))
    geometry = dict(frustum=frustum,
                    bounds=np.array([x[0],x[2],y[0],y[2],z[0],z[1]], np.float32),
                    bev_shape=np.array([view.ny,view.nx]),
                    prediction_shape=np.array([sample['img'].shape[1],view.num_depth+view.out_channels,
                                               *frustum.shape[1:3]]))
    def arguments(source):
        indices = pack_indices(source[3].numpy(), geometry, buckets)
        values = [source[0], source[1], *source[4:-1], source[-1].float()]
        values.extend(torch.from_numpy(v) for v in indices.values())
        return FRONT_INPUTS + list(indices), values

    names, values = arguments(prepared)
    outputs = OUTPUT_NAMES[:3] + ['occ_logits'] + OUTPUT_NAMES[4:]
    wrapper = Single(model, prepared[2], buckets).eval()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root/'s7_single.onnx'
    with torch.no_grad():
        export_module(wrapper, tuple(values), path, names, outputs, front=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    if [entry.name for entry in session.get_inputs()] != names:
        raise RuntimeError('Unexpected ONNX input order')
    rows = []
    report = [f'Checkpoint: {args.checkpoint}']
    previous = cache = None
    with torch.no_grad():
        for index in range(args.frames):
            data = sample_to_device(dataset, index, -1)
            source = list(make_export_inputs(model, data))
            if not torch.equal(source[2], prepared[2]):
                raise ValueError('image_wh differs from the exported size')
            meta = data['img_metas'][0]
            if previous is not None:
                dt = float(meta['timestamp'] - previous['timestamp'])
                if history_is_valid(dt, previous['scene_token'], meta['scene_token']):
                    source[4:7] = [torch.from_numpy(v) for v in cache]
                    source[7] = torch.from_numpy(np.asarray(meta['T_global_inv'] @ previous['T_global'],
                                                           dtype=np.float32)[None])
                    source[8] = torch.tensor([dt])
                    source[9] = torch.ones_like(source[9])
            previous = meta
            _, values = arguments(source)
            arrays = [v.numpy() for v in values]
            result = session.run(None, dict(zip(names, arrays)))
            cache = result[4:]
            expected = [v.numpy() for v in model.forward_export(*source)]
            aligned = align_cache_rows(expected,result)
            for name, a, b in zip(outputs, expected, aligned):
                np.testing.assert_allclose(a, b, rtol=.003, atol=.003, err_msg=f'frame {index}: {name}')
            occ_delta = abs(expected[3]-result[3])
            disagree = expected[3].argmax(-1)!=result[3].argmax(-1)
            top = np.partition(expected[3], -2, axis=-1)[...,-2:]
            assert np.all((top[...,1]-top[...,0])[disagree] <= 2*occ_delta.max(-1)[disagree]+1e-6)
            row = (f'frame={index} history={source[9].item()} max_occ_logit_error={occ_delta.max():.8g} '
                   f'category_changes={disagree.sum()}')
            print(row, flush=True)
            report.append(row)
            rows.append(write_frame(root/'calibration', index, names, arrays))
    np.savez(root/'host_geometry.npz', **geometry)
    (root/'buckets.json').write_text(json.dumps(buckets)+'\n')
    (root/'calibration/dataset.txt').write_text('\n'.join(rows)+'\n')
    (root/'validation.txt').write_text('\n'.join(report)+'\nvalidation_passed=True\n')


if __name__ == '__main__':
    main()

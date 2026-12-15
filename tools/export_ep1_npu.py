"""Export the S7 single ONNX for LQ560 (runtime OCC indices, no fixed extrinsics)."""
import argparse
import json
import warnings
from pathlib import Path
from types import MethodType

import numpy as np
import onnx
import torch
from mmdet.datasets import build_dataset
from torch import nn
from torch.nn import functional as F

from projects.mmdet3d_plugin.models.blocks import DeformableFeatureAggregation
from projects.mmdet3d_plugin.models.ep1.deployment import (
    INPUT_NAMES, OUTPUT_NAMES, RuntimeDetectionDeployment, history_is_valid)
from projects.mmdet3d_plugin.models.ep1.flashocc import IndexedLSSViewTransform
from tools.ep1_common import load_model, sample_to_device, make_export_inputs
from tools.prepare_runtime_inputs import pack_indices

# This notice concerns a future MMCV release, not this pinned environment.
warnings.filterwarnings("ignore", message=r"On January 1, 2023, MMCV will release.*", category=UserWarning)

FRONT_INPUTS = ['img', 'projection_mat'] + INPUT_NAMES[1:]
DEFAULT_BUCKETS = [(8, 2550), (16, 2820), (32, 700), (64, 240),
                   (128, 90), (256, 24), (512, 2)]


def align_cache_rows(expected, actual):
    """Compare jointly permuted TopK cache rows without changing model outputs.

    Tiny backend rounding differences can exchange nearly tied confidence ranks.
    Match encoded anchors one-to-one, then check features and confidence using
    that SAME assignment. Different selected targets still fail allclose.
    """
    from scipy.optimize import linear_sum_assignment
    aligned = list(actual[:4]) + [x.copy() for x in actual[4:]]
    for batch in range(expected[5].shape[0]):
        distance = np.linalg.norm(expected[5][batch, :, None] - actual[5][batch, None, :], axis=-1)
        rows, columns = linear_sum_assignment(distance)
        for index in (4, 5, 6):
            aligned[index][batch, rows] = actual[index][batch, columns]
    return aligned


def project_points_export(key_points, projection_mat, image_wh):
    """Project keypoints as ``2*x_norm, 2*y_norm`` with one reciprocal divide.

    Scaling the projection rows by ``2/image_wh`` folds the image-size
    normalization and the ``2*x-1`` grid conversion into the 4x4 matrix. The
    only remaining runtime divide is ``1/z`` on one channel, instead of the
    original two-channel ``xy/z`` followed by another division.
    """
    if image_wh is None:
        raise ValueError('Optimized S7 sampling expects image_wh')
    pts_extend = torch.cat([key_points, torch.ones_like(key_points[..., :1])], dim=-1)
    scale = torch.cat([2.0 / image_wh, image_wh.new_ones(image_wh.shape[:-1] + (2,))], dim=-1)
    matrix = projection_mat * scale[..., :, None]
    points = torch.matmul(matrix[:, :, None, None], pts_extend[:, None, ..., None]).squeeze(-1)
    z = torch.clamp(points[..., 2:3], min=1e-5)
    # GridSample zero-pads outside [-1,1] and the valid mask discards xy/z
    # outside (0,2).  Clamp xy to normalized [-1,3] *before* dividing so FP16
    # never sees huge 1/z or xy/z intermediates (on NPU those overflow to
    # inf/NaN and collapse the sampling grid).  In-range values are unchanged.
    z2 = torch.cat([z, z], dim=-1)
    xy = torch.maximum(torch.minimum(points[..., :2], 3.0 * z2), -z2)
    return torch.div(xy, z2)


def optimized_boundary_sampling(feature_maps, key_points, projection_mat,
                                image_wh=None, strict_image_bounds=False):
    """Per-level sampling in the native [cams, channels, queries, points] layout.

    Deliberately no [query, cams, ..., channel] permute here: the old export
    transposed the 32x larger value tensor. Keeping NHWC-like memory order
    makes the later grouping a free Reshape and only the small weights tensor
    is transposed.
    """
    points = project_points_export(key_points, projection_mat, image_wh)
    # points are 2*x_norm, 2*y_norm: the original 0..1 bounds become 0..2.
    valid_xy = (points > 0).to(points.dtype) * (points < 2).to(points.dtype)
    valid = valid_xy[..., 0] * valid_xy[..., 1]
    # project_points_export already bounds normalized xy/z to [-1, 3], so
    # grid is in [-2, 2] without an extra Clip op (OMG quantizes that Clip
    # output to 8-bit, which destroys sampling accuracy).
    grid = (points - 1).flatten(end_dim=1)
    bs, num_cams = feature_maps[0].shape[:2]
    num_anchor, num_pts = key_points.shape[1:3]
    features = []
    for feature_map in feature_maps:
        sampled = F.grid_sample(feature_map.flatten(end_dim=1), grid, align_corners=False)
        sampled = sampled.reshape(bs, num_cams, feature_map.shape[2], num_anchor, num_pts)
        if strict_image_bounds:
            sampled = sampled * valid[:, :, None, :, :].to(sampled)
        features.append(sampled.contiguous())
    return features


def optimized_rank_six_fusion(self, features, weights):
    """Fuse cameras per level, then add levels; no level Concat in the graph."""
    b, q, cams, levels, points, groups = weights.shape
    if len(features) != levels:
        raise ValueError(f'Expected {levels} sampled levels, got {len(features)}')
    group_dims = self.group_dims
    result = None
    for level, feature in enumerate(features):
        # [cams, C, q, points] -> [cams, groups, group_dims, q*points]
        values = feature.reshape(b, cams, groups, group_dims, q * points)
        # Only the small weights tensor needs the layout transpose.
        weight = weights[:, :, :, level].permute(0, 2, 4, 1, 3)
        weight = weight.reshape(b, cams, groups, 1, q * points)
        partial = (values * weight).sum(1).reshape(b, groups * group_dims, q * points)
        result = partial if result is None else result + partial
    return result.transpose(1, 2).reshape(b, q, points, self.embed_dims)


def export_module(module, args, path, inputs, outputs):
    from onnxsim import simplify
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
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def write_frame(root, frame, names, arrays):
    folder = root / f'{frame:04d}'
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, value in zip(names, arrays):
        path = folder / f'{name}.bin'
        value.tofile(path)
        paths.append(str(path))
    return ' '.join(paths)


class LabelOccHead(nn.Module):
    """Export-only channel-first OCC head: 1x1 Conv + in-graph ArgMax.

    The training head uses Linear on [B,X,Y,C], which forces a 128-channel
    NCHW->NHWC transpose.  A 1x1 Conv keeps NCHW and produces labels directly,
    matching the StreamPETR OCC deployment layout.
    """
    def __init__(self, head):
        super().__init__()
        self.final_conv = head.final_conv
        fc0, fc1 = head.predicter[0], head.predicter[2]
        self.conv0 = nn.Conv2d(fc0.in_features, fc0.out_features, 1, bias=True)
        self.conv1 = nn.Conv2d(fc1.in_features, fc1.out_features, 1, bias=True)
        with torch.no_grad():
            self.conv0.weight.copy_(fc0.weight[:, :, None, None])
            self.conv0.bias.copy_(fc0.bias)
            self.conv1.weight.copy_(fc1.weight[:, :, None, None])
            self.conv1.bias.copy_(fc1.bias)
        self.depth_bins = head.Dz
        self.num_classes = head.num_classes

    def forward(self, x):
        x = self.final_conv(x)
        x = self.conv0(x)
        x = F.softplus(x)
        x = self.conv1(x)
        batch, channels, height, width = x.shape
        if channels != self.depth_bins * self.num_classes:
            raise ValueError('Unexpected OCC head channels: %d' % channels)
        # Training order is [B,X,Y,Dz,C]; channel-first is [B,Dz,C,Y,X].
        x = x.reshape(batch, self.depth_bins, self.num_classes, height, width)
        return x.argmax(2).to(torch.int32)


class OnnxIndexedOcc(nn.Module):
    def __init__(self, branch, buckets, label=False):
        super().__init__()
        view = branch.view_transform
        self.depth_net, self.encoder = view.depth_net, branch.bev_encoder
        self.head = LabelOccHead(branch.occ_head) if label else branch.occ_head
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
    def __init__(self, model, image_wh, buckets, label=False):
        super().__init__(model, image_wh)
        self.model.occ_branch = OnnxIndexedOcc(self.model.occ_branch, buckets, label=label)
        for module in self.model.modules():
            if isinstance(module, DeformableFeatureAggregation):
                module.feature_sampling = optimized_boundary_sampling
                module.multi_view_level_fusion = MethodType(optimized_rank_six_fusion, module)

    def forward(self, img, projection_mat, *rest):
        history, indices = rest[:6], rest[6:]
        self.model.head.det_head.anchor_encoder.first = True
        det, boxes, quality, occ, *cache = self.model.forward_export(
            img, projection_mat, self.image_wh, indices, *history)
        return det, boxes, quality, occ, *cache


def export_s7_single(args):
    import onnxruntime as ort
    args.config = args.config or 'projects/configs/ep1/s7_det_occ_decoder4_fpn3_indexpool.py'
    args.checkpoint = args.checkpoint or 'ckpt/s7.pth'
    if args.frames < 2:
        raise SystemExit('S7 export expects at least two frames')
    buckets = json.loads(args.buckets.read_text()) if args.buckets else DEFAULT_BUCKETS
    if not buckets or any(w <= 0 or r <= 0 or w*r > 65535 for w, r in buckets):
        raise SystemExit('Each bucket requires positive dimensions and at most 65535 slots')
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
    x, y, z = (view.grid_config[k] for k in ('x', 'y', 'z'))
    geometry = dict(frustum=frustum,
                    bounds=np.array([x[0], x[2], y[0], y[2], z[0], z[1]], np.float32),
                    bev_shape=np.array([view.ny, view.nx]),
                    prediction_shape=np.array([sample['img'].shape[1], view.num_depth + view.out_channels,
                                               *frustum.shape[1:3]]))

    def arguments(source):
        indices = pack_indices(source[3].numpy(), geometry, buckets)
        values = [source[0], source[1], *source[4:-1], source[-1].float()]
        values.extend(torch.from_numpy(v) for v in indices.values())
        return FRONT_INPUTS + list(indices), values

    names, values = arguments(prepared)
    label_output = args.occ_output == 'label'
    outputs = (OUTPUT_NAMES[:3] + ['occ_label'] + OUTPUT_NAMES[4:]
               if label_output else OUTPUT_NAMES)
    wrapper = Single(model, prepared[2], buckets, label=label_output).eval()
    root = Path(args.output or 'onnx/s7').resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{root.name}.onnx'
    with torch.no_grad():
        export_module(wrapper, tuple(values), path, names, outputs)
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
            expected_raw = [v.numpy() for v in model.forward_export(*source)]
            expected = list(expected_raw)
            if label_output:
                logits = expected_raw[3]
                expected[3] = logits.argmax(-1).transpose(0, 3, 2, 1).astype(np.int32)
            aligned = align_cache_rows(expected, result)
            label_changes = 0
            for name, a, b in zip(outputs, expected, aligned):
                if name == 'occ_label':
                    label_changes = int(np.count_nonzero(a != b))
                    if label_changes:
                        margin = np.partition(logits, -2, axis=-1)[..., -2:]
                        margin = (margin[..., 1] - margin[..., 0]).transpose(0, 3, 2, 1)
                        bad = (a != b) & (margin > 2e-4)
                        if bad.any():
                            raise AssertionError(
                                f'frame {index}: {int(bad.sum())} non-tie OCC label changes')
                else:
                    np.testing.assert_allclose(a, b, rtol=.003, atol=.003,
                                               err_msg=f'frame {index}: {name}')
            if label_output:
                row = (f'frame={index} history={source[9].item()} '
                       f'occ_label_changes={label_changes}')
            else:
                occ_delta = abs(expected[3] - result[3])
                disagree = expected[3].argmax(-1) != result[3].argmax(-1)
                top = np.partition(expected[3], -2, axis=-1)[..., -2:]
                assert np.all((top[..., 1] - top[..., 0])[disagree] <= 2 * occ_delta.max(-1)[disagree] + 1e-6)
                row = (f'frame={index} history={source[9].item()} max_occ_logit_error={occ_delta.max():.8g} '
                       f'category_changes={disagree.sum()}')
            print(row, flush=True)
            report.append(row)
            rows.append(write_frame(root / 'calibration', index, names, arrays))
    np.savez(root / 'host_geometry.npz', **geometry)
    (root / 'buckets.json').write_text(json.dumps(buckets) + '\n')
    (root / 'calibration/dataset.txt').write_text('\n'.join(rows) + '\n')
    (root / 'validation.txt').write_text('\n'.join(report) + '\nvalidation_passed=True\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('s7',), default='s7',
                        help='S7: one ONNX with runtime OCC indices')
    parser.add_argument('--config', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--output', default=None,
                        help='S7 output directory (default onnx/s7)')
    parser.add_argument('--frames', type=int, default=4, help='S7 validation/calibration frames')
    parser.add_argument('--buckets', type=Path, help='optional JSON list of [width, row capacity] pairs')
    parser.add_argument('--occ-output', choices=('logits', 'label'), default='label',
                        help='logits: [B,X,Y,Dz,C] FP32; label: [B,Dz,Y,X] INT32 with in-graph argmax')
    args = parser.parse_args()
    return export_s7_single(args)


if __name__ == '__main__':
    main()

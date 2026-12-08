"""Export EP1 models for LQ560: S1/S6 fixed-or-dynamic and S7 single ONNX."""
import argparse
import json
import warnings
import sys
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
    DynamicRigDeployment, DYNAMIC_INPUT_NAMES, INPUT_NAMES, OUTPUT_NAMES,
    RuntimeDetectionDeployment, history_is_valid)
from projects.mmdet3d_plugin.models.ep1.flashocc import IndexedLSSViewTransform
from tools.ep1_common import (
    load_model, sample_to_device, make_export_inputs, occ_forward_projection)
from tools.prepare_runtime_inputs import pack_indices

# This notice concerns a future MMCV release, not this pinned environment.
warnings.filterwarnings("ignore", message=r"On January 1, 2023, MMCV will release.*", category=UserWarning)

FRONT_INPUTS = ['img', 'projection_mat'] + INPUT_NAMES[1:]
DEFAULT_BUCKETS = [(8, 3600), (16, 3000), (32, 800), (64, 320), (128, 112),
                   (256, 40), (512, 8), (1024, 2)]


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


def move_sampling_mask(model):
    """Move a 0/1 mask to grouped weights; preserve the original reduction order."""
    m = onnx.shape_inference.infer_shapes(model)
    by = {n.name: n for n in m.graph.node}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.value_info}
    insert = {}; changed = []
    for n in m.graph.node:
        if n.op_type != 'Mul' or not n.name.startswith('/det_head/layers.') or not n.name.endswith('/Mul_3') or n.name.count('/') != 3:
            continue
        base = n.name[:-len('Mul_3')]; target = by.get(base + 'Mul_5')
        if target is None:
            continue
        weights = target.input[1]; shape = shapes[weights]
        if len(shape) != 6 or shape[-1] != 1:
            continue
        q, cameras, levels, points, groups, _ = shape
        mask = n.input[1]; n.op_type = 'Identity'; del n.input[1:]
        key = base + 'small_mask_shape'; out = base + 'small_mask'; masked = base + 'masked_weights'
        m.graph.initializer.append(onnx.numpy_helper.from_array(np.array([q, cameras, 1, points, 1, 1], np.int64), key))
        insert[target.name] = [onnx.helper.make_node('Reshape', [mask, key], [out], name=out),
                               onnx.helper.make_node('Mul', [weights, out], [masked], name=masked)]
        target.input[1] = masked; changed.append(base)
    nodes = []
    for n in m.graph.node:
        nodes.extend(insert.get(n.name, [])); nodes.append(n)
    del m.graph.node[:]; m.graph.node.extend(nodes); del m.graph.value_info[:]
    onnx.checker.check_model(m)
    return m, changed


def aggregate_in_sampling_layout(model):
    """Reduce cameras and levels before transposing the sampled features."""
    model = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in model.graph.value_info}
    consumers = {}
    for node in model.graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)
    replacements = {}
    obsolete = set()
    for transpose in model.graph.node:
        if transpose.op_type != 'Transpose' or not transpose.name.endswith('/Transpose'):
            continue
        prefix = transpose.name.rsplit('/', 1)[0] + '/'
        if not prefix.startswith('/det_head/layers.') or prefix.count('/') != 3:
            continue
        chain = []
        current = transpose
        for kind in ('Identity', 'Reshape', 'Mul', 'ReduceSum', 'ReduceSum', 'Reshape'):
            users = consumers.get(current.output[0], [])
            if len(users) != 1 or users[0].op_type != kind or users[0].input[0] != current.output[0]:
                break
            current = users[0]
            chain.append(current)
        if len(chain) != 6:
            continue
        mask, reshape, multiply, cameras_sum, levels_sum, output = chain
        perm = next(onnx.helper.get_attribute_value(a) for a in transpose.attribute if a.name == 'perm')
        if list(perm) != [0, 4, 1, 2, 5, 3]:
            continue
        b, cams, levels, channels, queries, points = shapes[transpose.input[0]]
        q, c, l, p, groups, singleton = shapes[multiply.input[1]]
        if (b, q, c, l, p, singleton) != (1, queries, cams, levels, points, 1):
            continue
        group_width = channels // groups
        stem = prefix + 'sampling_layout_'
        nodes = []

        def constant(name, values):
            key = stem + name
            model.graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(values, dtype=np.int64), key))
            return key

        def op(kind, name, inputs, out=None, **attrs):
            key = stem + name
            out = out or key
            nodes.append(onnx.helper.make_node(kind, inputs, [out], name=key, **attrs))
            return out

        def view(name, value, shape, out=None):
            return op('Reshape', name, [value, constant(name + '_shape', shape)], out)

        # GridSample already produces camera, level, channel, query, point.
        # Transpose the grouped scalar weights instead of the 32x larger values.
        weights = view('weights_5d', multiply.input[1], [q, c, l, p, groups])
        weights = op('Transpose', 'weights_permute', [weights], perm=[1, 2, 4, 0, 3])
        weights = view('weights_flat', weights, [c*l*groups, 1, q*p])
        values = view('values_flat', transpose.input[0], [c*l*groups, group_width, q*p])
        values = op('Mul', 'weighted', [values, weights])
        values = view('separate_axes', values, [c, l, channels, q*p])
        axis = constant('sum_axis', [0])
        values = op('ReduceSum', 'sum_cameras', [values, axis], keepdims=0)
        values = op('ReduceSum', 'sum_levels', [values, axis], keepdims=0)
        values = op('Transpose', 'output_permute', [values], perm=[1, 0])
        view('output', values, [1, q, p, channels], output.output[0])
        replacements[output.name] = nodes
        obsolete.update([transpose.name, mask.name, reshape.name, multiply.name,
                         cameras_sum.name, levels_sum.name])
    new_nodes = []
    for node in model.graph.node:
        if node.name not in obsolete:
            new_nodes.extend(replacements.get(node.name, [node]))
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    return model, len(replacements)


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
    # torch.div with a tensor numerator exports as ONNX Div; a Python
    # `1.0 / z` becomes Reciprocal, which OMG 2.1.6 does not support.
    inverse = torch.div(torch.ones_like(z), z)
    return points[..., :2] * inverse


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
    outputs = OUTPUT_NAMES[:3] + ['occ_logits'] + OUTPUT_NAMES[4:]
    wrapper = Single(model, prepared[2], buckets).eval()
    root = Path(args.output or 'onnx/s7').resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / 's7.onnx'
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
            expected = [v.numpy() for v in model.forward_export(*source)]
            aligned = align_cache_rows(expected, result)
            for name, a, b in zip(outputs, expected, aligned):
                np.testing.assert_allclose(a, b, rtol=.003, atol=.003, err_msg=f'frame {index}: {name}')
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
    import onnxruntime as ort
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('s1', 's6', 's7'), default=None,
                        help='s7: one ONNX with runtime OCC indices; s1/s6: fixed or dynamic rig')
    parser.add_argument('--config', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--calibration-mode', choices=('dynamic', 'fixed'), default='dynamic')
    parser.add_argument('--calibration', help='npz with projection_mat, image_wh, occ_img2ego')
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--output', help='S1/S6: ONNX file path; S7: output directory (default onnx/s7)')
    parser.add_argument('--frames', type=int, default=4, help='S7 validation/calibration frames')
    parser.add_argument('--buckets', type=Path, help='S7 optional JSON list of [width, row capacity] pairs')
    parser.add_argument('--verbose-warnings', action='store_true', help='Print each export warning as well as recording it')
    parser.add_argument('--check-only', action='store_true', help='Validate an existing ONNX without exporting again')
    parser.add_argument('--no-simplify', dest='simplify', action='store_false',
                        help='Disable default onnxsim simplification for debugging')
    args = parser.parse_args()
    if args.model == 's7':
        return export_s7_single(args)

    args.checkpoint = args.checkpoint or 'ckpt/s6.pth'
    stem = Path(args.checkpoint).stem
    if args.config is None:
        if stem in ('q3', 'q4'):
            args.config = f'projects/configs/ep2/{stem}.py'
        else:
            args.config = 'projects/configs/ep1/s6_det_occ_decoder4_fpn3_fastbev.py'
    if args.simplify and not args.check_only:
        try:
            from onnxsim import simplify
        except ImportError:
            parser.error('Default simplification requires onnxsim; install it with python -m pip install onnxsim, or use --no-simplify for debugging')
    torch.manual_seed(0); torch.set_num_threads(4)
    from mmcv import Config
    cfg = Config.fromfile(args.config)
    qat_meta = None
    if cfg.get('qat'):
        from mmdet.models import build_detector
        from projects.mmdet3d_plugin.apis.ep2_qat import restore_qat_for_eval

        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        qat_meta = checkpoint.get('meta', {}).get('oritek_qat')
        cfg.model.img_backbone.pretrained = None
        model = restore_qat_for_eval(build_detector(cfg.model), checkpoint, cfg.qat, native_attention=False)
        del checkpoint

    else:
        cfg, model = load_model(args.config, args.checkpoint, device='cpu', export_checkpoint=True)
    model.eval()
    dataset = build_dataset(cfg.data.val)
    data = sample_to_device(dataset, args.sample_index, device=-1)
    original = list(make_export_inputs(model, data))
    suffix = "_fixed" if args.calibration_mode == "fixed" else ""
    output = Path(args.output or f'onnx/{stem}/{stem}{suffix}.onnx'); output.parent.mkdir(parents=True, exist_ok=True)
    if args.check_only and not args.calibration:
        args.calibration = str(output.with_suffix('.calibration.npz'))
    if args.calibration:
        with np.load(args.calibration, allow_pickle=False) as source:
            for index, key in [(1, 'projection_mat'), (2, 'image_wh'), (3, 'occ_img2ego')]:
                value = torch.from_numpy(source[key]).float()
                if value.shape != original[index].shape:
                    raise ValueError('Unexpected calibration shape for ' + key)
                original[index] = value
            calibration_source = str(source['provenance'].item()) if 'provenance' in source else str(args.calibration)
    else:
        calibration_source = 'nuScenes sample {} ({}) -- PREFLIGHT ONLY'.format(
            args.sample_index, dataset.data_infos[args.sample_index]['token'])
    np.savez(output.with_suffix('.calibration.npz'),
             projection_mat=original[1].numpy(), image_wh=original[2].numpy(),
             occ_img2ego=original[3].numpy(), provenance=np.array(calibration_source))
    fixed_rig = args.calibration_mode == 'fixed'
    input_names = DYNAMIC_INPUT_NAMES[:1] + DYNAMIC_INPUT_NAMES[3:] if fixed_rig else DYNAMIC_INPUT_NAMES
    wrapper = DynamicRigDeployment(model, original[2]).eval()
    inputs = [original[0], original[1], occ_forward_projection(original[3])] + original[4:]
    inputs[-1] = inputs[-1].float()
    report = dict(calibration=calibration_source, checkpoint=args.checkpoint,
                  initialization=cfg.get('load_from'), inputs=input_names, outputs=OUTPUT_NAMES, calibration_mode=args.calibration_mode,
                  host_validity_required=True, time_interval_dynamic=True,
                  npu_compilation_tested=False, qat=qat_meta)
    if not args.check_only:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            with torch.no_grad():
                torch.onnx.export(wrapper, tuple(inputs), str(output), opset_version=16,
                                  input_names=DYNAMIC_INPUT_NAMES, output_names=OUTPUT_NAMES,
                                  do_constant_folding=True)
        warning_rows = [dict(category=w.category.__name__, message=str(w.message),
                             filename=w.filename, lineno=w.lineno) for w in captured]
        report['export_warnings'] = dict(count=len(warning_rows), messages=list(dict.fromkeys(w['message'] for w in warning_rows)))
        if warning_rows:
            print('Export produced {} warnings; unique messages are included in the validation report'.format(len(warning_rows)), flush=True)
            for category in sorted(set(w['category'] for w in warning_rows)):
                unique = list(dict.fromkeys(w['message'] for w in warning_rows if w['category'] == category))
                print('  {}: {} distinct warning messages'.format(category,len(unique)), flush=True)
            if args.verbose_warnings:
                for w in captured:
                    sys.stderr.write(warnings.formatwarning(w.message,w.category,w.filename,w.lineno))
    graph = onnx.load(str(output))
    if qat_meta:
        # The SDK adapter adds a scope to node names used by the S6 passes.
        for node in graph.graph.node:
            if node.name.startswith('/model/'):
                node.name = node.name[len('/model'):]
        report['qdq_nodes'] = {op: sum(node.op_type == op for node in graph.graph.node)
                               for op in ('QuantizeLinear', 'DequantizeLinear')}
        report['quantization_export'] = 'SDK fake quant traced via PyTorch ONNX exporter'
        if not all(report['qdq_nodes'].values()):
            raise ValueError('QAT export lost the Q/DQ operators')
    for node in graph.graph.node:
        if node.op_type == 'Resize' and any(a.name == 'mode' and a.s == b'linear' for a in node.attribute):
            for a in node.attribute:
                if a.name == 'coordinate_transformation_mode' and a.s == b'half_pixel':
                    a.s = b'pytorch_half_pixel'
    if args.simplify and not args.check_only:
        graph, checked = simplify(graph)
        assert checked
    # Avoid the SDK's false QAT match on real pixel-coordinate clipping.
    rewritten = []
    for node in graph.graph.node:
        if node.op_type != 'Clip' or '/occ_branch/view_transform/' not in node.name:
            rewritten.append(node); continue
        bounds = [(i,x) for i,x in enumerate(node.input[1:]) if x]
        current = node.input[0]
        for j,(i,x) in enumerate(bounds):
            out = node.output[0] if j == len(bounds)-1 else node.name+'_lower_bound'
            rewritten.append(onnx.helper.make_node('Max' if i==0 else 'Min', [current,x], [out], name=node.name+'_bound_op_'+str(i)))
            current = out
    del graph.graph.node[:]; graph.graph.node.extend(rewritten)
    if not args.check_only:
        graph, masks = move_sampling_mask(graph)
        graph, layout_blocks = aggregate_in_sampling_layout(graph)
        if len(masks) != 4 or layout_blocks != 4:
            raise ValueError(f'Expected four sampling blocks, rewrote {layout_blocks}')
        report['sampling_layout_blocks'] = layout_blocks
    if fixed_rig:
        matrices = dict(zip(DYNAMIC_INPUT_NAMES[1:3], inputs[1:3]))
        for value in list(graph.graph.input):
            if value.name in matrices:
                graph.graph.initializer.append(
                    onnx.numpy_helper.from_array(matrices[value.name].numpy(), value.name))
                graph.graph.input.remove(value)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(output))
    options = ort.SessionOptions(); options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    debug_graph = onnx.ModelProto(); debug_graph.CopyFrom(graph)
    argmax = next(n for n in debug_graph.graph.node if n.op_type == 'ArgMax')
    debug_graph.graph.output.append(onnx.helper.make_tensor_value_info(argmax.input[0], onnx.TensorProto.FLOAT, [1,128,128,16,18]))
    session = ort.InferenceSession(debug_graph.SerializeToString(), sess_options=options, providers=['CPUExecutionProvider'])
    assert [x.name for x in session.get_inputs()] == input_names
    forbidden = ('If','ScatterElements','ScatterND')
    assert not any(n.op_type in forbidden for n in graph.graph.node)

    def check(name, values, source_occ=None):
        full = [values[0],values[1],original[2],original[3] if source_occ is None else source_occ] + list(values[3:-1]) + [values[-1] > .5]
        with torch.no_grad():
            ref = list(model.forward_export(*full))
            ref_logits = ref[3].numpy()
            ref[3] = ref[3].argmax(-1).to(torch.int32)
            ref = [x.numpy() for x in ref]
            fixed = [x.numpy() for x in wrapper(*values)]
        observed = session.run(None, {key: x.numpy() for key, x in zip(DYNAMIC_INPUT_NAMES, values) if key in input_names})
        actual, ort_logits = observed[:7], observed[7]
        logit_error = np.max(np.abs(ref_logits-ort_logits),axis=-1)
        sorted_logits = np.sort(ref_logits,axis=-1)
        gap = sorted_logits[...,-1]-sorted_logits[...,-2]
        changed = ref[3] != actual[3]
        logits_ok = np.allclose(ref_logits,ort_logits,rtol=3e-3,atol=3e-3)
        ties_ok = np.all(gap[changed] <= 2*logit_error[changed]+1e-6)
        if not logits_ok or not ties_ok:
            report.setdefault('validation_failures',[]).append(name+'/occ_logits_or_non_tied_class_change')
        report[name+'_occ'] = dict(max_logit_error=float(logit_error.max()),class_changes=int(changed.sum()),changed_max_margin=float(gap[changed].max()) if changed.any() else 0.,logits_allclose=bool(logits_ok))
        result = {}
        for label, expected, observed in [('source_vs_adapter',ref,fixed), ('adapter_vs_ort',fixed,actual)]:
            aligned = align_cache_rows(expected, observed)
            errors = {}
            for key, a, b in zip(OUTPUT_NAMES, expected, aligned):
                if key == 'occ_classes':
                    errors[key] = int(np.count_nonzero(a != b))
                    if label == 'source_vs_adapter' and not np.array_equal(a,b):
                        report.setdefault('validation_failures',[]).append(name+'/'+label+'/'+key)
                else:
                    errors[key] = float(np.abs(a-b).max())
                    if not np.allclose(a,b,rtol=3e-3,atol=3e-3):
                        report.setdefault('validation_failures',[]).append(name+'/'+label+'/'+key)
            result[label] = errors
        report[name] = result
        print(name, result, flush=True)
        return actual

    first = check('first', inputs)
    history = list(inputs)
    start = 3
    history[start:start+3] = [torch.from_numpy(x) for x in first[4:]]
    history[-1] = torch.ones(1)
    history[-2] = torch.tensor([.7])
    history[-3] = history[-3].clone(); history[-3][:,0,3] = -.3
    check('history_nondefault_dt', history)
    history[-1] = torch.zeros(1)
    reset = check('reset', history)
    for a,b in zip(first,reset): np.testing.assert_array_equal(a,b)
    next_data = sample_to_device(dataset, (args.sample_index+1) % len(dataset), device=-1)
    next_original = list(make_export_inputs(model,next_data))
    changed = list(inputs)
    changed[0],changed[1],changed[2] = next_original[0],next_original[1],occ_forward_projection(next_original[3])
    if fixed_rig:
        changed[1:3] = inputs[1:3]
        check('different_image_fixed_calibration', changed)
    else:
        check('different_sample_calibration',changed,next_original[3])
    report['output_shapes'] = [list(x.shape) for x in first]
    report['occ_output_bytes'] = int(first[3].nbytes)
    report['validation_passed'] = not report.get('validation_failures')
    report['ort_graph_optimization'] = 'disabled for direct numerical reference'
    from pprint import pformat
    output.with_suffix('.validation.txt').write_text(pformat(report,sort_dicts=False)+'\n')
    print('Saved',output,flush=True)
    if not report['validation_passed']:
        raise AssertionError('Numerical validation failed; inspect the validation report. Tolerances were not relaxed.')


if __name__ == '__main__':
    main()

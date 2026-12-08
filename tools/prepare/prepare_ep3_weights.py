"""Build a strict EP3 initialization from the trained S7 checkpoint.

The EP3 configs remove or resize a few structures; this script copies all
shape-compatible tensors and explicitly slices/maps the changed ones. It never
silently drops a target tensor: anything without a mapping stays at the target
model's initialized value and is listed in the report.
"""
import argparse
import json
import logging
from pathlib import Path

import torch

# mmcv logs every initialized parameter at INFO level; that dominates the
# preparation time on CPU-only shells.
logging.disable(logging.INFO)

# The EP3 configs all derive from S7 with these source dimensions.
SOURCE_ANCHORS = 450
SOURCE_TEMP = 300
SOURCE_LEVELS = 3
SOURCE_POINTS = 13
SOURCE_GROUPS = 8
SOURCE_LEARNABLE = 6

TARGET_ANCHOR_KEYS = {
    'head.det_head.instance_bank.instance_feature',
}
EXPECTED_FPN_PREFIXES = ('img_neck.lateral_convs.', 'img_neck.fpn_convs.')


def normalized_state(checkpoint):
    state = checkpoint.get('state_dict', checkpoint)
    return {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}


def fpn_source_key(key, fpn_levels):
    for prefix in EXPECTED_FPN_PREFIXES:
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        index, suffix = rest.split('.', 1)
        index = int(index)
        if index >= len(fpn_levels):
            return None
        return prefix + str(fpn_levels[index]) + '.' + suffix
    return None


def map_tensor(key, source, target_tensor, fpn_levels, target_levels, target_points,
               target_groups, target_learn):
    """Return (value, policy) or (None, reason) when no explicit mapping exists."""
    src = source.get(key)

    # FPN ModuleLists shrink; map target index to source index first.
    if fpn_levels is not None and key.startswith(EXPECTED_FPN_PREFIXES):
        source_key = fpn_source_key(key, fpn_levels)
        if source_key is None:
            return None, 'fpn index outside mapping'
        src = source.get(source_key)
        if src is not None and tuple(src.shape) == tuple(target_tensor.shape):
            return src.detach().clone(), 'fpn_level_remap:' + source_key

    if src is not None and tuple(src.shape) == tuple(target_tensor.shape):
        return src.detach().clone(), 'exact'

    # Query count reduction: keep the 150 new queries plus the first history slots.
    if key in TARGET_ANCHOR_KEYS and src is not None:
        if src.shape[1:] == target_tensor.shape[1:] and src.shape[0] >= target_tensor.shape[0]:
            return src[:target_tensor.shape[0]].detach().clone(), 'query_slice'

    # The 300-anchor file already provides the new anchor values; keep the target.
    if key == 'head.det_head.instance_bank.anchor':
        return None, 'keep_target_anchor_file'

    # Learnable key points: first `target_learn` groups of three rows.
    if 'kps_generator.learnable_fc.' in key and src is not None:
        if key.endswith('.weight') and src.ndim == 2:
            if src.shape[0] == SOURCE_LEARNABLE * 3:
                value = src.reshape(SOURCE_LEARNABLE, 3, src.shape[1])[:target_learn].reshape(-1, src.shape[1])
                if value.shape == target_tensor.shape:
                    return value.detach().clone(), 'learnable_point_slice'
        elif key.endswith('.bias') and src.ndim == 1:
            if src.shape[0] == SOURCE_LEARNABLE * 3:
                value = src.reshape(SOURCE_LEARNABLE, 3)[:target_learn].reshape(-1)
                if value.shape == target_tensor.shape:
                    return value.detach().clone(), 'learnable_point_slice'

    # weights_fc rows are [level, point, group] ordered.
    if '.weights_fc.' in key and src is not None:
        if key.endswith('.weight') and src.ndim == 2:
            if src.shape[0] == SOURCE_LEVELS * SOURCE_POINTS * SOURCE_GROUPS:
                value = src.reshape(SOURCE_LEVELS, SOURCE_POINTS, SOURCE_GROUPS, src.shape[1])
                value = value[:target_levels, :target_points, :target_groups]
                value = value.reshape(-1, src.shape[1])
                if value.shape == target_tensor.shape:
                    return value.detach().clone(), 'weights_fc_level_point_slice'
        elif key.endswith('.bias') and src.ndim == 1:
            if src.shape[0] == SOURCE_LEVELS * SOURCE_POINTS * SOURCE_GROUPS:
                value = src.reshape(SOURCE_LEVELS, SOURCE_POINTS, SOURCE_GROUPS)
                value = value[:target_levels, :target_points, :target_groups].reshape(-1)
                if value.shape == target_tensor.shape:
                    return value.detach().clone(), 'weights_fc_level_point_slice'

    return None, 'fresh_target_initialization'


def main():
    from mmcv import Config
    from mmdet.models import build_detector
    import projects.mmdet3d_plugin  # noqa: F401 - register components

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source', default='ckpt/s7.pth')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.img_backbone.pretrained = None
    model = build_detector(cfg.model)
    # Do not call model.init_weights(): every target tensor is either copied
    # from S7 or explicitly mapped; constructor defaults are enough for the few
    # fresh tensors, and full Xavier initialization dominates CPU-only time.
    target = model.state_dict()
    source = normalized_state(torch.load(args.source, map_location='cpu'))

    det = cfg.model.head.det_head
    target_levels = det.deformable_model.num_levels
    target_groups = det.deformable_model.num_groups
    target_learn = det.deformable_model.kps_generator.num_learnable_pts
    target_points = len(det.deformable_model.kps_generator.fix_scale) + target_learn
    target_anchors = det.instance_bank.num_anchor
    fpn_levels = cfg.get('ep3_init', {}).get('fpn_levels')

    merged, report = {}, {'exact': [], 'mapped': [], 'fresh': []}
    for key, value in target.items():
        mapped, policy = map_tensor(key, source, value, fpn_levels,
                                    target_levels, target_points, target_groups,
                                    target_learn)
        if mapped is None:
            merged[key] = value.detach().clone()
            report['fresh'].append(dict(target=key, shape=list(value.shape), reason=policy))
        else:
            merged[key] = mapped
            entry = dict(target=key, shape=list(value.shape), reason=policy)
            report['mapped' if policy != 'exact' else 'exact'].append(entry)

    missing, unexpected = model.load_state_dict(merged, strict=True)
    if missing or unexpected:
        raise RuntimeError(f'Strict load failed: missing={missing}, unexpected={unexpected}')

    output = Path(args.output or f'ckpt/{Path(args.config).stem}_from_s7_init.pth')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=merged, meta=dict(
        ep3_initialization=report,
        source=str(args.source),
        source_dimensions=dict(anchors=SOURCE_ANCHORS, temp=SOURCE_TEMP,
                               levels=SOURCE_LEVELS, points=SOURCE_POINTS,
                               groups=SOURCE_GROUPS, learnable=SOURCE_LEARNABLE),
        target_dimensions=dict(anchors=target_anchors, levels=target_levels,
                               points=target_points, groups=target_groups,
                               learnable=target_learn))), output)
    report_path = output.with_suffix('.report.json')
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), report=str(report_path),
                          exact=len(report['exact']), mapped=len(report['mapped']),
                          fresh=len(report['fresh'])), indent=2))


if __name__ == '__main__':
    main()

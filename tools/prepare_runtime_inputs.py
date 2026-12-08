"""Prepare EP1/S7 runtime inputs: validation geometry or S7 ONNX/ORTM indices."""
import argparse
import json
from pathlib import Path

import numpy as np


def ray_mapping(matrix, frustum, bounds, bev_shape):
    ny, nx = map(int, bev_shape)
    if matrix.ndim != 4 or matrix.shape[0] != 1 or matrix.shape[2:] != (4, 4):
        raise ValueError('Expected occ_img2ego shape [1,cameras,4,4]')
    if not np.isfinite(matrix).all():
        raise ValueError('Runtime calibration must be finite')
    xyz = (matrix[0, :, None, None, None, :3, :] @ frustum[None, ..., None])[..., 0]
    x0, dx, y0, dy, z0, z1 = bounds
    x = np.floor((xyz[..., 0] - x0) / dx).astype(np.int64)
    y = np.floor((xyz[..., 1] - y0) / dy).astype(np.int64)
    z = xyz[..., 2]
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= z0) & (z < z1)
    rays = np.flatnonzero(valid)
    cells = (y * nx + x)[valid]
    order = np.argsort(cells, kind='stable')
    cells, rays = cells[order], rays[order]
    occupied, starts, counts = np.unique(cells, return_index=True, return_counts=True)
    d, h, w, _ = frustum.shape
    pixels = rays // (d * h * w) * (h * w) + rays % (h * w)
    return occupied, starts, counts, rays, pixels


def pack_indices(matrix, geometry, buckets):
    occupied, starts, counts, rays, pixels = ray_mapping(
        matrix, geometry['frustum'], geometry['bounds'], geometry['bev_shape'])
    pending = np.arange(counts.size)
    output = {}
    zero_depth = int(np.prod(geometry['prediction_shape'][[0, 2, 3]]) * geometry['frustum'].shape[0])
    inverse = np.zeros(int(np.prod(geometry['bev_shape'])), np.int32)
    offset = 1
    for width, rows in buckets:
        eligible = pending[counts[pending] <= width]
        take = eligible[:rows]
        pending = pending[~np.isin(pending, take)]
        d = np.full((rows, width), zero_depth, np.int32)
        f = np.zeros_like(d)
        slots = np.arange(width)
        keep = slots[None, :] < counts[take, None]
        indices = (starts[take, None] + slots)[keep]
        d[:len(take)][keep] = rays[indices]
        f[:len(take)][keep] = pixels[indices]
        inverse[occupied[take]] = offset + np.arange(len(take))
        output[f'coors_depth_{offset}'] = d.reshape(-1)
        output[f'coors_img_{offset}'] = f.reshape(-1)
        offset += rows
    if pending.size:
        raise ValueError(f'S7 index capacity exceeded: {pending.size} cells cannot be packed; '
                         f'largest remaining cell has {counts[pending].max()} rays')
    output['coors_bev'] = inverse
    return output


def indices_main(args):
    matrix = np.load(args.occ_img2ego, allow_pickle=False).astype(np.float32)
    with np.load(args.geometry, allow_pickle=False) as geometry:
        arrays = pack_indices(matrix, geometry, json.loads(args.buckets.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        dtype = np.float32 if args.format == 'ortm' else np.int32
        value.astype(dtype, copy=False).tofile(args.output / f'{name}.bin')


def geometry_main(args):
    # Heavy dataset imports stay inside this mode so `s7-indices` is numpy-only.
    import torch
    from mmcv import Config
    from mmdet.datasets import build_dataset
    from tqdm import tqdm
    from tools.ep1_common import sample_to_device, occ_forward_projection

    torch.set_num_threads(2)
    cfg = Config.fromfile(args.config)
    dc = cfg.data.val.copy()
    dc.data_root = args.data_root.rstrip('/') + '/'
    dc.occ_root = dc.data_root + 'gts'
    ds = build_dataset(dc)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    count = min(len(ds), args.max_frames) if args.max_frames else len(ds)
    rows = []
    previous = None
    for i in tqdm(range(count), desc='Export geometry'):
        data = sample_to_device(ds, i, -1)
        meta = data['img_metas'][0]
        info = ds.data_infos[i]
        timestamp = float(meta['timestamp'])
        scene = meta['scene_token']
        dt = timestamp - previous[1] if previous else .5
        valid = previous is not None and previous[0] == scene and np.isfinite(dt) and 0 < dt <= 2
        transform = meta['T_global_inv'] @ previous[2] if valid else np.eye(4)
        file = info['token'] + '.npz'
        np.savez(out / file,
                 projection_mat=data['projection_mat'].numpy(),
                 occ_img2ego=data['occ_img2ego'].numpy(),
                 occ_ego2img=occ_forward_projection(data['occ_img2ego']).numpy(),
                 image_wh=data['image_wh'].numpy(),
                 history_transform=np.asarray(transform, np.float32)[None],
                 time_interval=np.array([dt if valid else .5], np.float32),
                 history_valid=np.array([float(valid)], np.float32))
        rows.append(dict(index=i, token=info['token'], scene_token=scene,
                         timestamp=timestamp, file=file))
        previous = (scene, timestamp, np.asarray(meta['T_global']))
    (out / 'manifest.json').write_text(json.dumps(dict(
        config=args.config, frames=rows,
        scope='Geometry only; ORTM also needs processed images and its own sequential history outputs.'
    ), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('geometry', help='Export per-frame validation geometry')
    p.add_argument('--config', required=True)
    p.add_argument('--output', default='val/geometry')
    p.add_argument('--data-root', default='data/nuscenes')
    p.add_argument('--max-frames', type=int)

    p = sub.add_parser('s7-indices', help='Pack S7 coors indices for one ONNX/ORTM call')
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--buckets', type=Path, required=True)
    p.add_argument('--occ-img2ego', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--format', choices=('ortm', 'onnx'), default='ortm',
                   help='ORTM external binary uses FP32, ONNX and OMG calibration use INT32')

    args = parser.parse_args()
    if args.command == 'geometry':
        geometry_main(args)
    else:
        indices_main(args)


if __name__ == '__main__':
    main()

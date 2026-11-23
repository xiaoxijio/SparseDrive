"""Pack S7's runtime indices for a single ONNX/ORTM call."""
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
    pixels = rays // (d*h*w) * (h*w) + rays % (h*w)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--occ-img2ego', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--format', choices=('ortm', 'onnx'), default='ortm',
                        help='ORTM external binary uses FP32, ONNX and OMG calibration use INT32')
    args = parser.parse_args()
    matrix = np.load(args.occ_img2ego, allow_pickle=False).astype(np.float32)
    with np.load(args.geometry, allow_pickle=False) as geometry:
        arrays = pack_indices(matrix, geometry, json.loads(args.buckets.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        dtype = np.float32 if args.format == 'ortm' else np.int32
        value.astype(dtype, copy=False).tofile(args.output / f'{name}.bin')


if __name__ == '__main__':
    main()

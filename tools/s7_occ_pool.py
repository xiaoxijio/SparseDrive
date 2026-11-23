"""Host-side S7 pooling between the two ORTM calls, using runtime image-to-ego matrices."""
import argparse
from pathlib import Path

import numpy as np


def pool_prediction(prediction, occ_img2ego, frustum, bounds, bev_shape):
    """Return [1,C,Y,X] from [camera,D+C,H,W] and a [1,camera,4,4] matrix."""
    cameras, channels, height, width = prediction.shape
    depth_bins = frustum.shape[0]
    ny, nx = map(int, bev_shape)
    if occ_img2ego.shape != (1, cameras, 4, 4) or frustum.shape != (depth_bins, height, width, 4):
        raise ValueError('Unexpected runtime matrix or frustum shape')
    if not np.isfinite(occ_img2ego).all() or not np.isfinite(prediction).all():
        raise ValueError('S7 matrices and depth/context inputs must be finite')
    xyz = (occ_img2ego[0, :, None, None, None, :3, :] @ frustum[None, ..., None])[..., 0]
    x0, dx, y0, dy, z0, z1 = bounds
    x = np.floor((xyz[..., 0] - x0) / dx).astype(np.int64)
    y = np.floor((xyz[..., 1] - y0) / dy).astype(np.int64)
    z = xyz[..., 2]
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= z0) & (z < z1)
    rays = np.flatnonzero(valid)
    out_channels = channels - depth_bins
    bev = np.zeros((ny * nx, out_channels), dtype=np.float32)
    if rays.size:
        cells = (y * nx + x)[valid]
        order = np.argsort(cells, kind='stable')
        cells, rays = cells[order], rays[order]
        occupied, starts = np.unique(cells, return_index=True)
        image_size = height * width
        pixels = rays // (depth_bins * image_size) * image_size + rays % image_size
        depth = prediction[:, :depth_bins]
        probability = np.exp(depth - depth.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        context = prediction[:, depth_bins:].transpose(0, 2, 3, 1).reshape(-1, out_channels)
        weighted = context[pixels] * probability.reshape(-1)[rays, None]
        bev[occupied] = np.add.reduceat(weighted, starts, axis=0)
    return np.ascontiguousarray(bev.reshape(1, ny, nx, out_channels).transpose(0, 3, 1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--prediction', type=Path, required=True, help='Front ORTM FP32 output binary')
    parser.add_argument('--occ-img2ego', type=Path, required=True, help='Current frame matrix array in NPY format')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.geometry, allow_pickle=False) as data:
        prediction = np.fromfile(args.prediction, dtype=np.float32).reshape(data['prediction_shape'])
        matrix = np.load(args.occ_img2ego, allow_pickle=False).astype(np.float32)
        pool_prediction(prediction, matrix, data['frustum'], data['bounds'], data['bev_shape']).tofile(args.output)


if __name__ == '__main__':
    main()

"""Precompute the 23 SparseDrive ORTM inputs for board validation frames.

This intentionally uses the same export model and pack_indices as the ONNX
export.  The resulting frame directories can be listed in a manifest and run
on the board without Python/preprocessing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmdet.datasets import build_dataset

from projects.mmdet3d_plugin.datasets.ep1 import crop_occ
from projects.mmdet3d_plugin.models.ep1.deployment import history_is_valid
from projects.mmdet3d_plugin.models.ep1.flashocc import IndexedLSSViewTransform
from tools.ep1_common import load_model, sample_to_device, make_export_inputs
from tools.export_ep1_npu import DEFAULT_BUCKETS, FRONT_INPUTS
from tools.prepare_runtime_inputs import pack_indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--limit', type=int, default=1,
                   help='number of frames; 0 means all validation frames')
    p.add_argument('--buckets', type=Path)
    p.add_argument('--skip-overflow', action='store_true',
                   help='skip frames whose OCC bucket capacity is exceeded')
    args = p.parse_args()
    torch.set_num_threads(4)
    buckets = json.loads(args.buckets.read_text()) if args.buckets else DEFAULT_BUCKETS
    cfg, model = load_model(args.config, args.checkpoint, device='cpu',
                            export_checkpoint=True)
    model.eval()
    view = model.occ_branch.view_transform
    if not isinstance(view, IndexedLSSViewTransform):
        raise SystemExit('Expected S7 indexed OCC branch')
    dataset = build_dataset(cfg.data.val)
    sample = sample_to_device(dataset, 0, -1)
    frustum = view.frustum.numpy()
    x, y, z = (view.grid_config[k] for k in ('x', 'y', 'z'))
    geometry = dict(frustum=frustum,
                    bounds=np.array([x[0], x[2], y[0], y[2], z[0], z[1]], np.float32),
                    bev_shape=np.array([view.ny, view.nx]),
                    prediction_shape=np.array([sample['img'].shape[1],
                                               view.num_depth + view.out_channels,
                                               *frustum.shape[1:3]]))
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    count = len(dataset) if args.limit == 0 else min(args.limit, len(dataset) - args.start)
    previous = cache = None
    frames = []
    skipped = []
    with torch.no_grad():
        for index in range(args.start, args.start + count):
            data = sample_to_device(dataset, index, -1)
            source = list(make_export_inputs(model, data))
            meta = data['img_metas'][0]
            if previous is not None:
                dt = float(meta['timestamp'] - previous['timestamp'])
                if history_is_valid(dt, previous['scene_token'], meta['scene_token']):
                    source[4:7] = [torch.from_numpy(v) for v in cache]
                    source[7] = torch.from_numpy(
                        np.asarray(meta['T_global_inv'] @ previous['T_global'],
                                   dtype=np.float32)[None])
                    source[8] = torch.tensor([dt])
                    source[9] = torch.ones_like(source[9])
            try:
                indices = pack_indices(source[3].numpy(), geometry, buckets)
            except ValueError as error:
                if not args.skip_overflow:
                    raise
                skipped.append(dict(index=index,
                                    token=dataset.data_infos[index]['token'],
                                    reason=str(error)))
                print(f'skip frame {index}: {error}', flush=True)
                continue
            names = FRONT_INPUTS + list(indices)
            values = [source[0], source[1], *source[4:-1], source[-1].float()]
            values.extend(torch.from_numpy(v.astype(np.float32))
                          for v in indices.values())
            frame = root / f'{index:05d}'
            frame.mkdir(parents=True, exist_ok=True)
            for name, value in zip(names, values):
                value.numpy().tofile(frame / f'{name}.bin')
            (frame / 'inputs.txt').write_text('\n'.join(n + '.bin' for n in names) + '\n')
            with np.load(dataset.get_occ_path(index)) as label:
                occ_gt = crop_occ(label['semantics'], dataset.occ_source_grid,
                                  dataset.occ_grid).transpose(2, 1, 0)
                occ_mask = crop_occ(label['mask_camera'], dataset.occ_source_grid,
                                    dataset.occ_grid).transpose(2, 1, 0)
            occ_gt.astype(np.uint8).tofile(frame / 'occ_gt.bin')
            occ_mask.astype(np.uint8).tofile(frame / 'occ_mask.bin')
            info = dataset.data_infos[index]
            images = [c['data_path'] for c in info['cams'].values()]
            ann = dataset.get_ann_info(index)
            (frame / 'meta.json').write_text(json.dumps(dict(
                index=index, token=info['token'], scene=meta['scene_token'],
                timestamp=float(meta['timestamp']), images=images,
                gt_boxes=ann['gt_bboxes_3d'].tolist(),
                gt_labels=ann['gt_labels_3d'].tolist())) + '\n')
            frames.append(str(frame.resolve()))
            outputs = model.forward_export(*source)
            cache = [v.numpy() for v in outputs[4:]]
            previous = meta
            print(f'frame {index} -> {frame}', flush=True)
    (root.parent / (root.name + '_manifest.txt')).write_text('\n'.join(frames) + '\n')
    (root.parent / (root.name + '_skipped.txt')).write_text(
        '\n'.join(f"{x['index']} {x['token']} {x['reason']}" for x in skipped) + ('\n' if skipped else ''))


if __name__ == '__main__':
    main()

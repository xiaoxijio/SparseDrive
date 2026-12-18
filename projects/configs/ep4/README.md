# EP4 D8 QAT configs for OMG-compilable QAT

All configs inherit `ep4/d8_qat.py` (architecture `ep3/d8.py`, 250 queries,
9 points, 3 decoder, 3 FPN; starts from `ckpt/d8.pth`).

## Background

Full-scope `d8_qat.py` QDQ graph fails OMG 2.1.6 after quantization:

```text
[E] Check node[28] DATACONVERT fail   # runtime coors / indexed OCC pooling
[E] Check node[491] RESHAPE2 fail     # TopK indices path
```

Export graph ablations with the existing checkpoint showed:
- excluding only `occ_branch.view_transform.depth_net` is NOT enough;
- excluding `occ_branch` removes the DATACONVERT failure, but TopK RESHAPE2
  still fails if detection head QDQ remains;
- excluding `occ_branch` + `cls_layers` still fails RESHAPE2;
- keeping QDQ only under `img_backbone` / `img_neck` / `occ_img_neck` passes
  OMG Load/Quant/Graph-Optimize stages (final backend generation was stopped
  during the long diagnostic run and should be verified after training).

So the realistic QAT config change is to restrict QAT scopes to backbone/necks;
OCC branch and detection head are left FP and handled by OMG PTQ/mixed precision.

## Configs

| config | QAT scopes | modules | intent |
|---|---|---:|---|
| `d8_qat_backbone.py` | `img_backbone`, `img_neck`, `occ_img_neck` | 58 | recommended first retrain; preserves OCC image neck QAT |
| `d8_qat_det_backbone.py` | `img_backbone`, `img_neck` | 55 | conservative fallback if the above still fails OMG backend |

No changes to `ep2_qat.py` are needed; both only use existing `scopes` support.

## Train

```bash
bash scripts/train_ep1.sh projects/configs/ep4/d8_qat_backbone.py
# conservative fallback
bash scripts/train_ep1.sh projects/configs/ep4/d8_qat_det_backbone.py
```

For 5-GPU machines adjust `num_gpus`, `batch_size` and the derived schedule
(`num_iters_per_epoch`, `freeze_observer_iter`) consistently with the previous
`d8_qat.py` run (global batch 60, 6 epochs, freeze observer after 3 epochs).

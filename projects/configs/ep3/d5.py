"""D5: S7 with a depth-reduced EfficientNetB0-noSE backbone (experimental).

The lite backbone keeps the same stage output channels/strides but uses
2/2/3 blocks in stages 3/4/5 instead of 3/3/4 (13 vs 16 blocks total).
This is the riskiest variant: the backbone is already small, so validate
small/far-object mAP carefully. It requires the S7-derived init.
"""
_base_ = '../ep1/s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep3/d5_backbone_lite'
load_from = 'ckpt/d5_from_s7_init.pth'
resume_from = None

model = dict(img_backbone=dict(
    type='EfficientNetB0NoSELite', pretrained=None,
    norm_eval=True, with_cp=True))

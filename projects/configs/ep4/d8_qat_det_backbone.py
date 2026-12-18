"""D8 QAT conservative fallback: quantize only detection backbone + FPN neck.

Leaves occ_img_neck, occ_branch, and head entirely FP for PTQ.  Use only if
d8_qat_backbone.py still hits OMG QDQ backend failures; lower QAT coverage.
"""
_base_ = './d8_qat.py'

work_dir = './work_dirs/ep4/d8_qat_det_backbone'

qat = dict(
    algorithm='fake_quantization',
    chip_type='LQ560ProV200',
    scopes=['img_backbone', 'img_neck'],
    quantize_linear=True,
    calibration_max_batch=1,
    freeze_observer_iter=1758,
    freeze_bn_iter=0,
    coalesced_sync=True,
)

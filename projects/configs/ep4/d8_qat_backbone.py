"""D8 QAT variant: coarse fallback quantizing only image backbone/necks.

Keeps QDQ only in img_backbone, img_neck and occ_img_neck (all Conv2d), leaving
OCC branch, detection head and OCC head FP for PTQ.  Use this only if the
targeted exclude variants still fail OMG QDQ compilation; accuracy impact from
losing OCC/detection-head QAT needs to be validated.
"""
_base_ = './d8_qat.py'

work_dir = './work_dirs/ep4/d8_qat_backbone'

qat = dict(
    algorithm='fake_quantization',
    chip_type='LQ560ProV200',
    scopes=['img_backbone', 'img_neck', 'occ_img_neck'],
    quantize_linear=True,
    calibration_max_batch=1,
    freeze_observer_iter=1758,
    freeze_bn_iter=0,
    coalesced_sync=True,
)

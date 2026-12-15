"""D8 QAT: Oritek LQ560ProV200 INT8 fake-quant fine-tuning from trained d8.pth.

Base architecture is exactly ep3/d8.py (250 queries = 150 new + 100 history,
9 sampling points, 3 decoder layers, 3 FPN levels, indexed OCC).  The QAT
converter (apis/ep2_qat.py, quantize_linear=True) converts Conv2d islands in
img_backbone / img_neck / occ_img_neck / occ_branch and Linear islands in
occ_branch / head.  Attention QK MatMul / Softmax, indexing, GridSample and
other geometry stay FP32 during QAT and are handled by OMG PTQ/mixed precision
at deploy time.

Start from the trained floating-point d8 checkpoint, not from random init:
    bash scripts/train_ep1.sh projects/configs/ep4/d8_qat.py
"""
_base_ = '../ep3/d8.py'

work_dir = './work_dirs/ep4/d8_qat'
load_from = 'ckpt/d8.pth'
resume_from = None

# SDK QAT fake quant runs in FP32; only native FlashAttention uses local
# FP16 autocast internally.  Global AMP is intentionally disabled.
fp16 = None

model = dict(img_backbone=dict(with_cp=False))

# Official Oritek QAT SDK 2.1.6: activation INT8 asymmetric per-tensor,
# weight INT8 symmetric per-channel, fake_quantization (not LSQ).
# depth_branch is training-only and not part of the deployment graph.
qat = dict(
    algorithm='fake_quantization',
    chip_type='LQ560ProV200',
    scopes=['img_backbone', 'img_neck', 'occ_img_neck', 'occ_branch', 'head'],
    quantize_linear=True,
    calibration_max_batch=1,
    freeze_observer_iter=1758,  # 3 epochs on 4x batch12 (586 iters/epoch)
    freeze_bn_iter=0,
    coalesced_sync=True,
)

# QAT fine-tuning schedule: same 6-epoch / 3516-iter budget as d8 FP training.
lr_config = dict(
    warmup_iters=500,
    warmup_ratio=0.1,
    min_lr_ratio=0.1,
)
optimizer_config = dict(grad_clip=dict(max_norm=25, norm_type=2))
find_unused_parameters = True

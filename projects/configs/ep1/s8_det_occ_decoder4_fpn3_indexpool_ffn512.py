'''S8: S7 indexed OCC pooling with S3's 512-channel detector FFN.'''
_base_ = './s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep1/s8_det_occ_decoder4_fpn3_indexpool_ffn512'
load_from = 'ckpt/s8_from_s7_s3_init.pth'
resume_from = None
model = dict(head=dict(det_head=dict(ffn=dict(feedforward_channels=512))))

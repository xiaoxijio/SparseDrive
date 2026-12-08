"""D3: S7 with 3 decoder rounds instead of 4.

The decoder layers are recurrent/shared, so no parameter shapes change; the
init file is S7 with the dropped layer entries removed for a clean strict load.
Each round includes temporal attention, deformable sampling, FFN and refinement.
"""
_base_ = '../ep1/s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep3/d3_decoder3'
load_from = 'ckpt/d3_from_s7_init.pth'
resume_from = None

num_decoder = 3
model = dict(head=dict(det_head=dict(
    num_decoder=3,
    operation_order=(
        ['gnn', 'norm', 'deformable', 'ffn', 'norm', 'refine']
        + ['temp_gnn', 'gnn', 'norm', 'deformable', 'ffn', 'norm', 'refine'] * 2
    )[2:])))

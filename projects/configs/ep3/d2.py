"""D2: S7 with 9 sampling points (7 fixed + 2 learnable) instead of 13.

The deformable aggregation cost scales with num_pts. The fixed 7 points are
kept; only learnable points are reduced from 6 to 2. Requires a S7-derived
init because weights_fc and learnable_fc output sizes change.
"""
_base_ = '../ep1/s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep3/d2_points9'
load_from = 'ckpt/d2_from_s7_init.pth'
resume_from = None

model = dict(
    head=dict(det_head=dict(
        deformable_model=dict(
            kps_generator=dict(num_learnable_pts=2)))))

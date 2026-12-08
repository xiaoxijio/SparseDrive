"""D1: S7 with 300 anchors / 150 history instead of 450 / 300.

Keeps 150 new-instance queries (same as S7) and halves the temporal history.
The sampling/attention cost scales with total queries, so this is a direct
speed ablation. Requires a 300-anchor k-means file and a S7-derived init.
"""
_base_ = '../ep1/s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep3/d1_query300'
load_from = 'ckpt/d1_from_s7_init.pth'
resume_from = None

model = dict(
    head=dict(det_head=dict(
        instance_bank=dict(
            num_anchor=300,
            num_temp_instances=150,
            anchor='data/kmeans/kmeans_det_300.npy'))))

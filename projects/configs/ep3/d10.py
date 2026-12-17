"""D10: D8 with reduced current-frame queries (200 total queries).

D8 uses 150 new-instance queries + 100 history queries.  D10 reduces the
current-frame capacity to 100 new-instance queries while keeping history at
100, so total queries are 200 (100 new + 100 history).  Compared with D9
(150 new + 50 history), this trades current detection recall for longer
history retention.  Keeps D7/D8's 9 sampling points, 3 decoder rounds and
3 detection FPN levels.

Requires the 200-row anchor file and decoder top-k=200.
"""
_base_ = './d8.py'

work_dir = './work_dirs/ep3/d10_query200_new100'
load_from = 'ckpt/d10_from_s7_init.pth'
resume_from = None

model = dict(head=dict(det_head=dict(
    instance_bank=dict(
        num_anchor=200,
        num_temp_instances=100,
        anchor='data/kmeans/kmeans_det_200.npy'),
    decoder=dict(num_output=200))))

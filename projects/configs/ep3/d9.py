"""D9: D8 with a more aggressive history reduction (200 total queries).

D8 kept the 150 new-instance queries and reduced history to 100 with almost
no mAP change.  D9 keeps the current-frame capacity unchanged (150 new
queries) and halves history again to 50, so total queries are 200.  Reducing
current/new queries would directly reduce detection recall; history is the
safer next step.  D9 keeps D7's 9 points, 3 decoder rounds and 3 FPN levels.

Requires a 200-row anchor file and decoder top-k=200.
"""
_base_ = './d8.py'

work_dir = './work_dirs/ep3/d9_query200'
load_from = 'ckpt/d9_from_s7_init.pth'
resume_from = None

model = dict(head=dict(det_head=dict(
    instance_bank=dict(
        num_anchor=200,
        num_temp_instances=50,
        anchor='data/kmeans/kmeans_det_200.npy'),
    decoder=dict(num_output=200))))

"""D8: D7 with 250 total queries (150 new + 100 history).

This is the first query-reduction step after D7.  D1 showed that halving the
history from 300 to 150 cost only about 0.5 mAP, so D8 reduces history again
to 100 while keeping the 150 new-instance queries unchanged.  It keeps D7's
9 sampling points, 3 decoder rounds and all 3 detection FPN levels.

A 250-row anchor file is required.  The decoder top-k must also be reduced to
250, otherwise it would try to select 300 outputs from 250 queries.
"""
_base_ = './d7.py'

work_dir = './work_dirs/ep3/d8_query250'
load_from = 'ckpt/d8_from_s7_init.pth'
resume_from = None

model = dict(head=dict(det_head=dict(
    instance_bank=dict(
        num_anchor=250,
        num_temp_instances=100,
        anchor='data/kmeans/kmeans_det_250.npy'),
    decoder=dict(num_output=250))))

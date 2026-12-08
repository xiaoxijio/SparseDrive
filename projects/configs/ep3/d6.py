"""D6: combine D1-D4 (300/150 queries, 9 points, 3 decoder rounds, 2 FPN levels).

Run the individual ablations first and only train this combined variant after
their accuracy/speed trade-offs are known. It needs the 300-anchor file and a
S7-derived init; the OCC branch is unchanged.
"""
_base_ = '../ep1/s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep3/d6_combined'
load_from = 'ckpt/d6_from_s7_init.pth'
resume_from = None

strides = [8, 16]
num_decoder = 3
operation_order = (
    ['gnn', 'norm', 'deformable', 'ffn', 'norm', 'refine']
    + ['temp_gnn', 'gnn', 'norm', 'deformable', 'ffn', 'norm', 'refine'] * 2
)[2:]
model = dict(
    img_neck=dict(start_level=1, end_level=2, num_outs=2),
    depth_branch=dict(num_depth_layers=2),
    head=dict(det_head=dict(
        num_decoder=3,
        operation_order=operation_order,
        instance_bank=dict(
            num_anchor=300,
            num_temp_instances=150,
            anchor='data/kmeans/kmeans_det_300.npy'),
        deformable_model=dict(
            num_levels=2,
            kps_generator=dict(num_learnable_pts=2)))))
ep3_init = dict(fpn_levels=[0, 1])

train_pipeline = [
    {'to_float32': True, 'type': 'LoadMultiViewImageFromFiles'},
    {'coord_type': 'LIDAR',
     'file_client_args': {'backend': 'disk'},
     'load_dim': 5,
     'type': 'LoadPointsFromFile',
     'use_dim': 5},
    {'type': 'ResizeCropFlipImage'},
    {'downsample': [8, 16], 'type': 'MultiScaleDepthMapGenerator'},
    {'type': 'BBoxRotation'},
    {'source_grid': {'x': [-40.0, 40.0, 0.4], 'y': [-40.0, 40.0, 0.4], 'z': [-1.0, 5.4, 0.4]},
     'target_grid': {'x': [-25.6, 25.6, 0.4], 'y': [-25.6, 25.6, 0.4], 'z': [-1.0, 5.4, 0.4]},
     'type': 'PrepareOccEP1'},
    {'type': 'PhotoMetricDistortionMultiViewImage'},
    {'mean': [123.675, 116.28, 103.53],
     'std': [58.395, 57.12, 57.375],
     'to_rgb': True,
     'type': 'NormalizeMultiviewImage'},
    {'class_dist_thred': [55, 55, 55, 55, 55, 55, 55, 55, 55, 55],
     'type': 'CircleObjectRangeFilter'},
    {'classes': ['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                 'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'],
     'type': 'InstanceNameFilter'},
    {'type': 'NuScenesSparse4DAdaptor'},
    {'keys': ['img', 'timestamp', 'projection_mat', 'image_wh', 'gt_depth',
              'focal', 'gt_bboxes_3d', 'gt_labels_3d', 'occ_img2ego',
              'voxel_semantics', 'mask_camera'],
     'meta_keys': ['T_global', 'T_global_inv', 'timestamp', 'instance_id', 'scene_token'],
     'type': 'Collect'}]
data = dict(train=dict(pipeline=train_pipeline))

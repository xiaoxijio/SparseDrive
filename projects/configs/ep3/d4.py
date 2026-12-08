"""D4: S7 with 2 detection FPN levels (stride 8/16) instead of 3 (8/16/32).

Dropping stride32 is the conservative choice: it removes one third of the
deformable levels while keeping the high-resolution stride8 feature for small
objects. If more speed is needed, try start_level=2 (16/32) separately.
The OCC branch still uses backbone stride16/32 features and is unchanged.
"""
_base_ = '../ep1/s7_det_occ_decoder4_fpn3_indexpool.py'

work_dir = './work_dirs/ep3/d4_fpn2'
load_from = 'ckpt/d4_from_s7_init.pth'
resume_from = None

strides = [8, 16]
model = dict(
    img_neck=dict(start_level=1, end_level=2, num_outs=2),
    depth_branch=dict(num_depth_layers=2),
    head=dict(det_head=dict(
        deformable_model=dict(num_levels=2))))
# Source FPN level indices kept by this config: 0=stride8, 1=stride16.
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

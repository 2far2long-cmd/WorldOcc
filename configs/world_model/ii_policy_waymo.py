"""Closed-loop ego Warp-Recenter config for Occ3D-Waymo.

Consumed by ``worldocc/eval/fidelity/occ_iou.py`` (``--config``) and
``worldocc/simulator/actor_env.py::env_data_cfg``.  Only the ``data`` block is
needed for the tokenizer-free ego fidelity run (``--planner gt`` or an ego PPO
model); the world-model / tokenizer weights are irrelevant to the occupancy
fidelity metric.

Actor erase-print is out of scope for Waymo (no tracking ids in the release), so
the pipeline contains no actor transforms.
"""
occ_class_names = ['others', 'barrier', 'bicycle', 'bus', 'car',
                   'construction_vehicle', 'motorcycle', 'pedestrian',
                   'traffic_cone', 'trailer', 'truck', 'driveable_surface',
                   'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation',
                   'free']

# Native Occ3D-Waymo cadence is 10 Hz; evaluate at 10 Hz by default.
# Set --load-interval 5 on the CLI to reproduce the I2-World 2 Hz protocol.
load_interval = 1

dataset_type = 'WaymoClosedLoopDataset'
data_root = 'data/waymo/'

test_pipeline = [
    dict(type='LoadStreamOcc3D', to_long=True, dataset_type='waymo'),
    dict(type='Collect3D',
         keys=['voxel_semantics'],
         meta_keys=(
             'occ_index', 'occ_path', 'scene_token', 'scene_name',
             'curr_to_future_ego_rt', 'gt_ego_lcf_feat', 'gt_ego_fut_cmd',
         )),
]

test_data_config = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file=data_root + 'waymo_infos_val.pkl',
    pose_file=data_root + 'cam_infos_vali.pkl',
    split='validation',
    pipeline=test_pipeline,
    classes=occ_class_names,
    test_mode=True,
    load_interval=load_interval,
    load_previous_frame_number=0,
    load_future_frame_number=6,
    use_sequence_group_flag=False,
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    val=test_data_config,
    test=test_data_config,
)

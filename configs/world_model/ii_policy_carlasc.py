"""Closed-loop ego Warp-Recenter config for CarlaSC (Cartesian Test split).

Consumed by ``worldocc/eval/fidelity/occ_iou.py``.  CarlaSC grids are
128x128x8 @ 0.4 m (ego-centred), 12 classes (free=11, free-last remap), 10 Hz.
Run with the CarlaSC grid flags:
    --num-classes 12 --free-id 11 --bev-range 25.6 --bev-res 0.4 \
    --bev-size 128 --z-start 0 --dt 0.1 --load-interval 1
"""
occ_class_names = ['building', 'barrier', 'other', 'pedestrian', 'pole',
                   'road', 'ground', 'sidewalk', 'vegetation', 'vehicle',
                   'bicycle', 'free']

load_interval = 1

dataset_type = 'CarlaSCOccDataset'
data_root = 'data/carlasc/Cartesian'

test_pipeline = [
    dict(type='LoadStreamOcc3D', to_long=True, dataset_type='carlasc'),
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
    split='Test',
    scene_folder='cartesian/evaluation',
    pose_subdir='cartesian',
    pose_convention='ego2world',
    pipeline=test_pipeline,
    classes=occ_class_names,
    test_mode=True,
    load_interval=load_interval,
    load_future_frame_number=6,
    load_previous_frame_number=0,
    use_sequence_group_flag=False,
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    val=test_data_config,
    test=test_data_config,
)

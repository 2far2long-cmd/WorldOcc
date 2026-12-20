_base_ = ['../_base_/datasets/nus-3d.py', '../_base_/default_runtime.py']

dataset_name = 'occ3d'
eval_metric = 'bbox_actor'

evaluation = dict(interval=1, by_epoch=True)

class_weights = [0.0727, 0.0692, 0.0838, 0.0681, 0.0601, 0.0741, 0.0823, 0.0688, 0.0773, 0.0681, 0.0641, 0.0527, 0.0655, 0.0563, 0.0558, 0.0541, 0.0538, 0.0468]

occ_class_names = ['others','barrier', 'bicycle', 'bus', 'car', 'construction_vehicle','motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
                    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation','free']

# OCC3D class IDs that represent self-propelled agents (capable of moving).
# Included: bicycle(2), bus(3), car(4), construction_vehicle(5),
#           motorcycle(6), pedestrian(7), trailer(9), truck(10).
# Excluded (static / non-agent): barrier(1), traffic_cone(8), scene classes(11-17).
DYNAMIC_CLASS_IDS = {2, 3, 4, 5, 6, 7, 9, 10}

bda_aug_conf = dict(
    rot_lim=(-0, 0),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5
)

grid_config = {
    'x': [-40, 40, 1.6],
    'y': [-40, 40, 1.6],
    'z': [-1, 5.4, 1.6],
    'depth': [1.0, 45.0, 0.5],
}

point_cloud_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]

train_load_future_frame_number = 6
train_load_previous_frame_number = 0
test_load_future_frame_number = 6
test_load_previous_frame_number = 4

train_sequences_split_num = 2
test_sequences_split_num = 1

num_gpus = 8
samples_per_gpu = 8
workers_per_gpu = 4
total_epoch = 48
num_iters_per_epoch = int(28130 // (num_gpus * samples_per_gpu) * 4.554)
eval_interval = 200
val_samples = 1000

num_classes = len(occ_class_names)
max_actor_num = 48
disp_thres = 1.5
base_channel = 64
z_height = 16
class_embeds_dim = 16
n_e_ = 512
vq_frame_number = 4
previous_frame = 4
future_frame = 6
embed_dims = base_channel * 2
_ffn_dim_ = embed_dims * 2
pos_dim = embed_dims // 2

row_num_embed = 50
col_num_embed = 50

memory_frame_number = 5
task_mode = 'generate'

vqvae_cfg = dict(
    type='IISceneTokenizer',
    empty_idx=occ_class_names.index('free'),
    class_weights=class_weights,
    num_classes=num_classes,
    class_embeds_dim=class_embeds_dim,
    embed_loss_weight=1.0,
    frame_number=4,
    vq_channel=base_channel * 2,
    grid_config=grid_config,
    encoder=dict(
        type='Encoder2D',
        ch=base_channel,
        out_ch=base_channel,
        ch_mult=(1, 2, 4),
        num_res_blocks=(2, 2, 4),
        attn_resolutions=(50,),
        dropout=0.0,
        resamp_with_conv=True,
        in_channels=z_height * class_embeds_dim,
        resolution=200,
        z_channels=base_channel * 2,
        double_z=False,
    ),
    vq=dict(
        type='IntraInterVectorQuantizer',
        n_e=n_e_,
        e_dim=base_channel * 2,
        beta=1.,
        z_channels=base_channel * 2,
        recover_time=4,
        use_voxel=False
    ),
    decoder=dict(
        type='Decoder2D',
        ch=base_channel,
        out_ch=z_height * class_embeds_dim,
        ch_mult=(1, 2, 4),
        num_res_blocks=(2, 2, 4),
        attn_resolutions=(50,),
        dropout=0.0,
        resamp_with_conv=True,
        in_channels=z_height * class_embeds_dim,
        resolution=200,
        z_channels=base_channel * 2,
        give_pre_end=False
    ),
    focal_loss=dict(
        type='CustomFocalLoss',
        loss_weight=10.0,
    )
)

model = dict(
    type='II_World_Latent',
    point_cloud_range=point_cloud_range,
    vqvae_ckpt='ckpts/scene_tokenizer_4f.pth',
    eval_metric=eval_metric,
    previous_frame_exist=True if train_load_previous_frame_number > 0 else False,
    previous_frame=previous_frame,
    train_future_frame=train_load_future_frame_number,
    test_future_frame=test_load_future_frame_number,
    test_previous_frame=test_load_previous_frame_number,
    memory_frame_number=memory_frame_number,
    task_mode=task_mode,
    test_mode=False,
    max_actor_num=max_actor_num,
    num_classes=num_classes,
    trajs_loss=dict(
        type='TrajLoss',
        loss_weight=0.01,
    ),
    rotation_loss=dict(
        type='RotationLoss',
        loss_weight=1.0,
    ),
    actor_pos_loss=dict(
        type='ActorMSELoss',
        loss_weight=0.1,
        smooth=True,
    ),
    actor_rot_loss=dict(
        type='ActorRotationLoss',
        loss_weight=1,
    ),
    actor_class_loss=dict(
        type='ActorFocalLoss',
        gamma=2.0,
        alpha=0.25,
        loss_weight=1,
    ),
    actor_sizes_loss=dict(
        type='ActorMSELoss',
        loss_weight=0.1,
        smooth=True,
    ),
    actor_valid_loss=dict(
        type='ActorFocalBCELoss',
        gamma=2.0,
        alpha=0.75,
        loss_weight=5,
    ),
    pose_encoder=dict(
        type='PoseEncoder',
        history_frame_number=memory_frame_number,
    ),
    transformer=dict(
        type='II_Former_Latent',
        embed_dims=embed_dims,
        output_dims=embed_dims,
        use_class_size=True,
        point_cloud_range=point_cloud_range,
        history_frame_number=memory_frame_number,
        task_mode=task_mode,
        max_actor_num=max_actor_num,
        num_classes=num_classes,
        ms_actor_attn=dict(
            type='MultiScaleActorDeformableAttention',
            embed_dims=embed_dims, num_heads=8, num_levels=3, num_points=4,
            learned_ref=False),
        low_encoder=dict(
            type='II_FormerEncoder',
            num_layers=3,
            return_intermediate=True,
            transformerlayers=dict(
                type='II_FormerEncoderLayer',
                use_plan=True,
                use_actor=False,
                attn_cfgs=[
                    dict(type='SelfAttention', embed_dims=embed_dims, dropout=0.0, num_levels=1),
                    dict(type='CrossPlanAttention', embed_dims=embed_dims, dropout=0.0, num_levels=1),
                ],
                conv_cfgs=dict(embed_dims=embed_dims, stride=2),
                operation_order=('self_attn', 'norm', 'cross_attn', 'norm', 'conv'),
            )
        ),
        high_encoder=dict(
            type='II_FormerEncoder',
            num_layers=3,
            transformerlayers=dict(
                type='II_FormerEncoderLayer',
                use_plan=False,
                use_actor=True,
                attn_cfgs=[
                    dict(type='SelfAttention', embed_dims=embed_dims, dropout=0.0, num_levels=1),
                    dict(type='TemporalFusion', embed_dims=embed_dims,
                         hisotry_number=memory_frame_number, dropout=0.0, num_levels=1),
                    dict(type='DeformableActorCrossAttention',
                         embed_dims=embed_dims, num_heads=8,
                         num_levels=1, num_points=4, num_classes=0,
                         self_attn=False, learned_ref=False),
                ],
                ffn_cfgs=dict(type='FFN', embed_dims=embed_dims,
                              feedforward_channels=_ffn_dim_, ffn_drop=0.0,
                              act_cfg=dict(type='ReLU', inplace=True)),
                operation_order=('self_attn', 'norm', 'temporal_fusion', 'norm',
                                 'actor_cross_attn', 'norm', 'ffn', 'norm'),
            )
        ),
        positional_encoding=dict(
            type='PositionalEncoding',
            num_feats=pos_dim,
            row_num_embed=row_num_embed,
            col_num_embed=col_num_embed,
        )
    ),
    vqvae=vqvae_cfg,
)

# Data
dataset_type = 'NuScenesWorldDataset'
data_root = 'data/nuscenes/'
file_client_args = dict(backend='disk')

train_pipeline = [
    dict(type='LoadStreamOcc3D', to_long=True),
    dict(type='MovingObjectFilter', dynamic_class_ids=DYNAMIC_CLASS_IDS, dis_thres=1.0),
    dict(type='LoadActorCondition'),
    dict(type='PadToMaxActor', max_actor_num=max_actor_num),
    dict(type='Collect3D',
         keys=['voxel_semantics'],
         meta_keys=(
             'start_of_sequence', 'bda_mat', 'scene_name',
             'occ_index', 'occ_path', 'future_occ_path',
             'previous_occ_path', 'voxel_semantics',
             'curr_to_future_ego_rt',
             'actor_ego_trajs', 'actor_ego_yaws',
             'actor_frame_masks', 'actor_class_labels',
             'actor_sizes', 'actor_ego_z_bottoms',
             'gt_ego_lcf_feat', 'gt_ego_fut_cmd',
         )),
]

test_pipeline = [
    dict(type='LoadStreamOcc3D', to_long=True),
    dict(type='MovingObjectFilter', dynamic_class_ids=DYNAMIC_CLASS_IDS, dis_thres=1.0),
    dict(type='LoadActorCondition'),
    dict(type='PadToMaxActor', max_actor_num=max_actor_num),
    dict(type='Collect3D',
         keys=['voxel_semantics'],
         meta_keys=(
             'start_of_sequence', 'bda_mat', 'scene_name',
             'occ_index', 'occ_path', 'future_occ_path',
             'previous_occ_path', 'voxel_semantics',
             'curr_to_future_ego_rt',
             'actor_ego_trajs', 'actor_ego_yaws',
             'actor_frame_masks', 'actor_class_labels',
             'actor_sizes', 'actor_ego_z_bottoms',
             'gt_ego_lcf_feat', 'gt_ego_fut_cmd',
         )),
]

share_data_config = dict(
    type=dataset_type,
    classes=occ_class_names,
    use_sequence_group_flag=True,
    dataset_name=dataset_name,
    eval_metric=eval_metric,
    load_previous_data=True,
)

test_data_config = dict(
    pipeline=test_pipeline,
    load_future_frame_number=test_load_future_frame_number,
    load_previous_frame_number=test_load_previous_frame_number,
    ann_file=data_root + 'world-nuscenes_infos_val.pkl')

data = dict(
    samples_per_gpu=samples_per_gpu,
    workers_per_gpu=workers_per_gpu,
    test_dataloader=dict(runner_type='IterBasedRunnerEval'),
    train=dict(
        data_root=data_root,
        ann_file=data_root + 'world-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        classes=occ_class_names,
        test_mode=False,
        load_future_frame_number=train_load_future_frame_number,
        load_previous_frame_number=train_load_previous_frame_number,
        sequences_split_num=train_sequences_split_num,
        use_sequence_group_flag=True,
    ),
    val=test_data_config,
    test=test_data_config)

for key in ['val', 'train', 'test']:
    data[key].update(share_data_config)

# Optimizer
lr = 1e-3
optimizer = dict(type='AdamW', lr=lr, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2),)

step_epoch = 36
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[num_iters_per_epoch * step_epoch,])

checkpoint_epoch_interval = 1
runner = dict(type='IterBasedRunner', max_iters=total_epoch * num_iters_per_epoch)
checkpoint_config = dict(interval=checkpoint_epoch_interval * num_iters_per_epoch)

custom_hooks = [
    dict(type='GitHashHook', priority='VERY_HIGH'),
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        priority='NORMAL',
        interval=2 * num_iters_per_epoch,
    ),
    dict(
        type='ScheduledSampling',
        total_iter=total_epoch * num_iters_per_epoch,
        loss_iter=None,
    ),
    dict(
        type='ActorDetectorVisHook',
        interval=500,
        priority='LOW',
    ),
]

revise_keys = None
find_unused_parameters = False

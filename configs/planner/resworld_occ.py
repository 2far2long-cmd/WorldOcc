"""ResWorld-Occ: ResWorld planning head fed by a 3-frame occ-token context.

Front-end: LoadStreamLatentToken loads precomputed scene-tokenizer latents
[current, prev1, prev2] -> [3, 128, 50, 50]; ResWorldOcc feeds the token
directly to the ResWorldHead at its native 128-dim embedding (no projection,
same line as BEV-Planner).  The head's losses are loss_plan_reg (refined) and
loss_plan_reg_init (prior trajectory) -- masked L1 on the per-step
commanded-mode offsets, the released ResWorld training signal.

This file is the BASE variant as released: ego status via the raw 18-dim
nuScenes can-bus (``ego_status_dim=18``, ``ego_lcf_feat_idx=None``).  The
WorldOcc report rows instead inherit the bev-planner ego-status convention and
feed the official 9-dim ego-lcf (driven at inference) -- see
``resworld_occ_ego_in_bev.py`` (ego-in-BEV, SE-modulated fused BEV) and
``resworld_occ_ego_in_bev_plan.py`` (also ``ego_lcf_feat_idx=[0..8]`` ego-in-
Plan).  The camera-feature depth aux loss of the released GeoBEV/RCSample is
not ported (it supervises per-pixel camera depth, not the BEV; the frozen
scene tokenizer supplies the geometric precision in occ space).

Training schedule below matches the released ResWorld config: AdamW lr 1e-4,
wd 1e-2, grad clip 35, linear warmup 500 iters (ratio 1/3), step decay at
epoch 24, EpochBased 12 epochs, samples_per_gpu=2.
"""
_base_ = ['../world_model/ii_generate_world.py']

# occ-token context (ResWorld setting): 2 PAST + 1 CURRENT frame
# (LoadStreamLatentToken load_previous=True -> [curr, prev1, prev2]).
# The head's 6-step future targets (gt_ego_fut_trajs) are decoupled via
# load_future_frame_number=6, which is NOT part of the model input.
load_future_frame_number = 6
test_load_future_frame_number = 6
load_previous_frame_number = 2
test_load_previous_frame_number = 2

_dim_ = 128
_ffn_dim_ = _dim_ * 2
_ffn_cfg_ = dict(type='FFN', embed_dims=_dim_, feedforward_channels=_ffn_dim_)
bev_h_ = 50
bev_w_ = 50

# Replace the ii_world model with ResWorldOcc
model = dict(
    type='ResWorldOcc',
    num_frames=3,
    fut_ts=6,
    ego_fut_mode=3,
    ego_lcf_feat_idx=None,   # base ResWorld (no ego status in the decoder)
    pts_bbox_head=dict(
        type='ResWorldHead',
        embed_dims=_dim_,
        num_frames=3,
        grid_config=dict(x=[-40, 40, 1.6], y=[-40, 40, 1.6], z=[-1, 5.4, 1.6]),
        num_reg_fcs=2,
        ego_lcf_feat_idx=None,
        ego_status_dim=18,       # base: the released raw 18-dim can-bus
        ego_status_in_bev=True,  # ego-in-BEV (SE over the fused BEV)
        valid_fut_ts=6,
        bev_h=bev_h_,
        bev_w=bev_w_,
        num_query=300,
        num_classes=18,
        in_channels=_dim_,
        positional_encoding=dict(
            type='LearnedPositionalEncoding',
            num_feats=_dim_ // 2,
            row_num_embed=bev_h_,
            col_num_embed=bev_w_),
        latent_decoder=dict(
            type='CustomTransformerDecoder',
            num_layers=3,
            return_intermediate=False,
            transformerlayers=dict(
                type='BaseTransformerLayer',
                attn_cfgs=[dict(type='MultiheadAttention',
                                embed_dims=_dim_, num_heads=8)],
                ffn_cfgs=_ffn_cfg_,
                operation_order=('self_attn', 'norm', 'ffn', 'norm'))),
        res_latent_decoder=dict(
            type='CustomTransformerDecoder',
            num_layers=3,
            return_intermediate=False,
            transformerlayers=dict(
                type='BaseTransformerLayer',
                attn_cfgs=[dict(type='MultiheadAttention',
                                embed_dims=_dim_, num_heads=8)],
                ffn_cfgs=_ffn_cfg_,
                operation_order=('self_attn', 'norm', 'ffn', 'norm'))),
        way_decoder=dict(
            type='CustomTransformerDecoder',
            num_layers=1,
            return_intermediate=False,
            transformerlayers=dict(
                type='BaseTransformerLayer',
                attn_cfgs=[dict(type='MultiheadAttention',
                                embed_dims=_dim_, num_heads=8)],
                ffn_cfgs=_ffn_cfg_,
                operation_order=('cross_attn', 'norm', 'ffn', 'norm'))),
        loss_plan_reg=dict(type='L1Loss', loss_weight=10.0),
    ),
)

# Data: LoadStreamLatentToken gives [current, future1, future2] tokens
train_pipeline = [
    dict(type='LoadStreamLatentToken',
         data_path='data/nuscenes/save_dir/token_4f',
         load_previous=True),
    dict(type='Collect3D', keys=['latent']),
]
test_pipeline = [
    dict(type='LoadStreamLatentToken',
         data_path='data/nuscenes/save_dir/token_4f',
         load_previous=True),
    dict(type='Collect3D', keys=['latent']),
]

# Override the base's data (3-frame context: current + 2 future tokens).
_occ_classes = ['others', 'barrier', 'bicycle', 'bus', 'car',
                'construction_vehicle', 'motorcycle', 'pedestrian',
                'traffic_cone', 'trailer', 'truck', 'driveable_surface',
                'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation',
                'free']
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesWorldDataset',
        data_root='data/nuscenes/',
        ann_file='data/nuscenes/world-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        classes=_occ_classes,
        test_mode=False,
        load_future_frame_number=6,
        load_previous_frame_number=2,
        sequences_split_num=2,
        use_sequence_group_flag=True,
        load_previous_data=True,
    ),
    val=dict(
        type='NuScenesWorldDataset',
        data_root='data/nuscenes/',
        ann_file='data/nuscenes/world-nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
        classes=_occ_classes,
        test_mode=True,
        load_future_frame_number=6,
        load_previous_frame_number=2,
        use_sequence_group_flag=True,
        load_previous_data=True,
    ),
    test=dict(
        type='NuScenesWorldDataset',
        data_root='data/nuscenes/',
        ann_file='data/nuscenes/world-nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
        classes=_occ_classes,
        test_mode=True,
        load_future_frame_number=6,
        load_previous_frame_number=2,
        use_sequence_group_flag=True,
        load_previous_data=True,
    ),
)

# Optimizer / runner
lr = 1e-4
optimizer = dict(type='AdamW', lr=lr, weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=1.0 / 3, step=[24, ])
runner = dict(type='EpochBasedRunner', max_epochs=12, max_iters=None)

# The ORIGINAL ResWorld has no GT-annealing (init-trajectory + one-shot
# deformable refinement); no custom hooks needed.

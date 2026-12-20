"""ResWorld-Occ, extended to 36 epochs (resumed from the 12-epoch run).

Keeps the faithful architecture/loss; extends the schedule so the lr drops
10x at epoch 24 (the original config's step=[24] never fired within its
12-epoch run).  Used with --resume-from work_dirs/resworld_occ/.../epoch_12*.
"""
_base_ = ['resworld_occ.py']

runner = dict(type='EpochBasedRunner', max_epochs=36, max_iters=None)
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=1.0 / 3, step=[24, ])

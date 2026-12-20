"""ResWorld-Occ, resumed with a smaller batch for many more gradient steps.

The original ResWorld trained at batch 1 (~337k steps over 12 epochs); our
first run used bs 8/GPU (~16.8k steps) and under-fit (L2 1s 0.77 vs 0.14).
Resume from the 12-epoch run with samples_per_gpu=2 (bs 8 total, ~4x more
steps per epoch) and 36 epochs with the faithful step-[24] decay.
"""
_base_ = ['resworld_occ.py']

data = dict(samples_per_gpu=2, workers_per_gpu=4)
runner = dict(type='EpochBasedRunner', max_epochs=36, max_iters=None)
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=1.0 / 3, step=[24, ])

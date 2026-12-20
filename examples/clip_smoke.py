"""A CPU-only counterfactual. Run with python -m examples.clip_smoke."""
import numpy as np

from worldocc.simulator.clip_drive import ClipDrive
from worldocc.simulator.clip_map import ClipMap, FREE, TICKS_PER_FRAME, TICK_HZ


def crossing():
    # A synthetic 100 m square road. The crossing car moves independently
    # of the ego and reaches the centre line after one second.
    n = 7
    meta = dict(id='crossing', depth=16, origin=[-125, -125], shape=[250, 250],
                route=[[4 * k, 0] for k in range(n)], yaw=[0] * n, speed=8,
                actorStep=TICKS_PER_FRAME, windows=[], offsets=[0] * (n + 1),
                actors=[dict(id=0, label=4, size=[4.5, 1.8],
                             path=[[k * TICKS_PER_FRAME, 8, 8 - 4*k, -np.pi/2]
                                   for k in range(n)])])
    flags = np.ones(meta['shape'], dtype=np.uint8)
    static = np.full((*flags.shape, meta['depth']), FREE, dtype=np.uint8)
    static[:, :, 1] = 11  # driveable surface
    return ClipMap(meta, flags, static, np.empty(0, dtype=np.uint32))


def main():
    scene = crossing()
    for name, keys in [('Coast', []), ('Brake', ['s'])]:
        drive = ClipDrive(scene)
        result = drive.step(keys, steps=scene.period)
        print(f"{name}: {result['status']} at {result['tick']/TICK_HZ:.2f} s, "
              f"x={result['state'][1]:.2f} m, {len(result['sparse'])} voxels")
        assert not result['truncated'] and result['sparse'].size
        if name == 'Coast':
            assert result['contact'] and result['tick'] % TICKS_PER_FRAME
        else:
            assert result['status'] == 'End of clip' and not result['contact']


if __name__ == '__main__':
    main()

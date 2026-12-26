"""Data-independent tests for the public Bench entry point."""
import json
from pathlib import Path

import numpy as np
import pytest

from examples.clip_smoke import crossing, main
from worldocc.simulator.world import WorldOccBenchEnv
from worldocc.simulator.clip_map import TrafficFrame, level_from_map
from worldocc.eval.closedloop.runner import evaluate, summarize
from tools.clip_map.build_bench import build_scene
from tools.clip_map.assets import inspect


def test_crossing():
    main()


def test_ilqr_episode_isolation(tmp_path, monkeypatch):
    """A mid-decision collision must not shift the next rollout's controls."""
    from worldocc.simulator.clip_env import WorldOccBenchEnv as ClipEnv
    from worldocc.simulator import clip_world

    path = tmp_path / 'crossing.wmap'
    path.touch()
    monkeypatch.setattr(clip_world, 'load_clip_map', lambda _: crossing())
    batch = dict(clip_map_path=path)
    reused = ClipEnv(iter([batch, batch]))
    first = evaluate(reused, None, 'go-straight')
    assert first['term'] == 'collision'
    assert first['ticks'] % clip_world.TICKS_PER_FRAME != 0
    # Change the requested motion so a stale straight command is observable.
    turn = np.column_stack((4. * np.arange(1, 7), .25 * np.arange(1, 7)**2))

    def start(env):
        env.reset()
        info = env.step(turn)[-1]
        return info['world_pose']

    fresh = ClipEnv(iter([batch]))
    np.testing.assert_array_equal(start(reused), start(fresh))


def test_no_fallback():
    with pytest.raises(ValueError):
        WorldOccBenchEnv(iter([]), sim_backend='frame')
    env = WorldOccBenchEnv(iter([dict(clip_scene='scene-9876')]))
    with pytest.raises(ValueError, match='clip_root'):
        env.reset()


def test_render():
    scene = crossing()
    for k, angle in enumerate((0., .77, np.pi, -1.2)):
        state = (10*k+1, 7.1*k, 3., angle)
        frame = TrafficFrame(level_from_map(scene), k)
        layer, live = frame.render(.1), frame.overlay(state)
        np.testing.assert_array_equal(scene.render_grid(state, layer, live),
                                      scene.render_occ(state, layer, live))


def test_build_and_bench(tmp_path):
    path = tmp_path / 'scene-1234.npz'
    grids = np.full((4, 200, 200, 16), 17, np.uint8)
    grids[:, :, :, 1] = 11
    steps = np.tile(np.eye(4), (3, 1, 1))
    steps[:, 0, 3] = -2.
    ann = dict(ego_from_sensor=np.eye(4).tolist(), instance_tokens=[],
               gt_boxes=[], gt_names=[])
    np.savez_compressed(path, scene=path.stem, ref=grids, rt=steps,
                        annotations=json.dumps([ann]*len(grids)))
    stats = build_scene((path, tmp_path, 16))
    asset = path.with_suffix('.wmap')
    assert inspect(asset)['sha256'] == stats['sha256']
    env = WorldOccBenchEnv(iter([dict(clip_map_path=asset)]))
    calls = []
    check = env.world._check_tick_collision

    def capture(k, j, *poses):
        calls.append(poses)
        return check(k, j, *poses)

    env.world._check_tick_collision = capture
    result = evaluate(env, None, 'go-straight')
    assert result['term'] == 'finish' and not env.world.truncated
    assert result['ticks'] == len(calls) < 30
    assert result['rc'] == 1 and result['end_distance_m'] <= 2
    assert np.linalg.norm(calls[-1][:2] - env.world._clip_map.route[-1]) > 2
    assert summarize({}, [result])['finish_episodes'] == 1
    np.testing.assert_allclose(np.array(calls)[1:, :3], np.array(calls)[:-1, 3:])
    assert summarize({}, [result])['worldocc_score'] == pytest.approx(100., abs=.1)
    with pytest.raises(ValueError):
        summarize({}, [result, result])


@pytest.mark.parametrize("case,reason,tick", [
    ("arc", "finish", 2),
    ("distance", "finish", 2),
    ("contact", "collision", 2),
    ("support", "scene_support", 1),
    ("last_tick", "finish", 60),
    ("timeout", "scene_end", 60),
    ("short", "scene_end", 60),
    ("short_contact", "collision", 2),
])
def test_finish_priority(tmp_path, monkeypatch, case, reason, tick):
    """A 60 m route with uneven samples and a 10 m/s constant-speed ego."""
    from worldocc.simulator import clip_world
    path = tmp_path / 'gate.wmap'
    path.touch()
    scene = crossing()
    short = case.startswith("short")
    # Nonuniform sampling. Index progress and arc length disagree.
    start = 38 if short else (20 if case == 'distance' else -20)
    scene.route[:, 0] = np.linspace(start, 40, len(scene.route))
    scene.route[-2, 0] = 39.9
    scene.meta['route'] = scene.route.tolist()
    monkeypatch.setattr(clip_world, 'load_clip_map', lambda _: scene)
    env = WorldOccBenchEnv(iter([dict(clip_map_path=path)]))
    env.reset()
    w = env.world
    monkeypatch.setattr(w.controller, 'decode', lambda *_: (0., 0.))
    w._velo = 10.
    w._ego_world[0] = dict(distance=37., last_tick=7., timeout=6.5).get(case, 36.)
    if short:
        # Stay inside the radius with >=95% progress for the entire clip.
        w._velo = 0.
        w._ego_world[0] = 40.
    monkeypatch.setattr(scene, 'clearance', lambda x, *_: 0 if case == 'support' and x >= 37 else 5)
    monkeypatch.setattr(w, '_check_tick_collision',
                        lambda k, j, *_: case.endswith('contact') and j == 2)
    while not w.done:
        _, _, _, trunc, event = env.step(np.zeros((6, 2)))
    assert (w.term_reason, event['tick']) == (reason, tick)
    assert event['finished'] == (reason == 'finish')
    assert trunc == (reason in ('scene_support', 'scene_end'))
    with pytest.raises(RuntimeError):
        env.step(np.zeros((6, 2)))

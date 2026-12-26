"""Parity and physics tests for the migrated clip-map simulator backend.

Tests that need the private demo clip packages skip when the local cache is
absent; all reference values were produced by the browser runtime
(``WorldOcc-Drive-Pages/clip-map.js`` + ``recording.js`` + ``sim.js``).
"""
from pathlib import Path

import numpy as np
import pytest

from worldocc.simulator.clip_map import (
    TrafficFrame, edited_layer, footprint, level_from_map, load_clip_map,
    local_pose,
)
from worldocc.simulator.clip_drive import ClipDrive

CACHE = Path.home() / ".cache" / "worldocc-drive" / "clip-maps"


def _map(name):
    path = CACHE / f"{name}.wmap"
    if not path.exists():
        pytest.skip(f"missing cached clip map {path}")
    return load_clip_map(path)


@pytest.mark.parametrize("name,entries,boxsums,combined,render_hash", [
    ("scene-0092", 2141,
     [209055.8347, -1387.0953, -4326.6251, 2805.904, 1873.049],
     dict(k0="25026e88706dd4a9", k10="63998b3582051aa8",
          k20="51468fba5da4f899", k30="ce88342719b792f4",
          k39="1ecb4b95b5697362"),
     "ce0f76fd7778e9b8"),
    ("waymo-007", 3522,
     [302137.5973, 69726.3696, 3067.3966, 10587.29, 5173.64],
     dict(k0="287b22165064dd77", k10="ad772541cbaa9bdf",
          k20="9e1026c18ccd7e6c", k30="8a3dbf7e07ac8818",
          k39="cc8f097b5993b91a"),
     "9d5adf1f1308450c"),
])
def test_clip_map_matches_browser_runtime(name, entries, boxsums, combined,
                                          render_hash):
    import hashlib
    m = _map(name)
    assert sum(len(t) for t in m.timeline) == entries
    sums = [0.0] * 5
    for tick in m.timeline:
        for aid in sorted(tick):
            a = tick[aid]
            for i in range(5):
                sums[i] += float(a.box[i])
    assert np.allclose(sums, boxsums, atol=5e-4)
    for k in (0, 10, 20, 30, 39):
        layer = m.layer(k)
        c = m.combined(k, layer)
        assert hashlib.sha256(c.tobytes()).hexdigest()[:16] == combined[f"k{k}"]
    # Traffic frame sampling/boxes use the same static+residual physics.
    tf = TrafficFrame(level_from_map(m), 10, [])
    assert len(tf.boxes(0)) == (5 if name == "scene-0092" else 11)
    assert tf.sample(5, 1, 0.3) == {"contact": False, "road": 1.0}
    # Render parity at a displaced frame-10 pose.
    k = 10
    x, y, yaw = m.route[k][0] + 2, m.route[k][1] + 1, m.yaw[k] + 0.25
    sparse, info = m.render((k * 10, x, y, yaw), m.layer(k))
    digest = hashlib.sha256(
        (sparse.ravel() % 256).astype(np.uint8).tobytes()).hexdigest()[:16]
    assert digest == render_hash
    assert (info["known"], info["raw"]) == (
        (38099, 35965) if name == "scene-0092" else (38121, 35963))


def test_clip_map_geometry_matches_browser():
    m = _map("scene-0092")
    for k, x, y, yaw, clear in [
        (0, 0, 0, 0, 37.75), (10, 5, 1, 0.3, 37.4753),
        (20, 12, -2, -0.4, 36.6949), (30, 20, 3, 1.2, 34.5768),
    ]:
        assert abs(m.clearance(x, y, yaw) - clear) < 5e-4
        fp = footprint(m.combined(k, m.layer(k)),
                       local_pose(m.meta, k, x, y, yaw), 1.8, 4.5, m, k)
        assert fp["road"] == 1.0 and fp["contact"] is False


@pytest.mark.parametrize("name,mode,keys,ticks,status,step_xy", [
    ("scene-0092", "recorded", "w", 80, "", (49.10925, 0.0)),
    ("waymo-007", "recorded", "w", 80, "", (45.8574, 0.0)),
    ("scene-0092", "normal", "", 120, "", (44.97, 0.0)),
])
def test_clip_drive_coasting_and_steering_parity(name, mode, keys, ticks,
                                                 status, step_xy):
    m = _map(name)
    d = ClipDrive(m, "free" if mode != "recorded" else mode, 0,
                  traffic=mode)
    for _ in range(ticks):
        d.advance(list(keys))
        if d.status:
            break
    assert d.status == status
    assert d.tick == ticks
    assert d.contact is False
    assert abs(d.state[1] - step_xy[0]) < 1e-5
    assert abs(d.state[2] - step_xy[1]) < 1e-5


@pytest.mark.parametrize("name,mode,keys,contact_tick", [
    ("scene-0092", "recorded", "wa", 24),
    ("waymo-007", "recorded", "wa", 29),
    ("scene-0092", "normal", "wa", 24),
    ("waymo-007", "normal", "wa", 29),
    ("scene-0092", "adversarial", "wd", 19),
    ("waymo-007", "adversarial", "wd", 38),
])
def test_clip_drive_contact_timing_matches_drive(name, mode, keys,
                                                 contact_tick):
    m = _map(name)
    d = ClipDrive(m, "free" if mode != "recorded" else mode, 0,
                  traffic=mode)
    for _ in range(80):
        d.advance(list(keys))
        if d.status:
            break
    assert d.contact is True
    assert d.tick == contact_tick
    assert d.status == "Obstacle contact"


def test_clip_worldstate_gt_following_and_metrics():
    import math
    from worldocc.simulator.world import WorldOccBenchEnv
    from worldocc.simulator.traj_controller import GtReplayPlanner
    from worldocc.metrics.clip_metrics import score_clip_episode

    m = _map('scene-0092')
    class _Meta:
        pass
    meta = _Meta()
    meta.data = {
        'occ_path': 'gts/scene-0092/x/labels.npz',
        'curr_to_future_ego_rt': np.tile(np.eye(4, dtype=np.float32),
                                         (len(m.route), 1, 1)),
        'occ_index': np.arange(len(m.route)),
        'gt_ego_lcf_feat': np.zeros((len(m.route), 3), np.float32),
    }
    batch = {'img_metas': meta,
             'voxel_semantics': np.full((len(m.route) + 1, 200, 200, 16),
                                        17, np.uint8)}
    class _DS:
        data_infos = [{'occ_path': 'gts/scene-0092/x/labels.npz',
                       'scene_token': 's'}]
    env = WorldOccBenchEnv(
        iter([batch]), _DS(), None, device='cpu', traffic_mode='gt',
        num_actors=0, controller='ilqr', solver='numba', deviation_term=0,
        min_ep_steps=1, sim_backend='clip', clip_root=CACHE)
    env.reset()
    env._gt_replay = GtReplayPlanner(env)
    records = []
    done = False
    while not done:
        obs, reward, done, trunc, info = env.step(
            env._gt_replay.plan(env._get_obs()))
        ev = env.world.events['ego']
        pose = np.asarray(ev['world_pose'], np.float64)
        speed = float(env.world._velo)
        yaw = float(pose[2])
        records.append(dict(
            tick=int(ev['tick']), time_s=float(ev['tick']) * 0.05,
            world_pose=pose.copy(), contact=bool(ev['collided']),
            contact_tick=ev['contact_tick'],
            scene_support=bool(ev['scene_support']),
            coverage_margin=float(ev['coverage_margin']),
            world_velocity=np.array([speed * math.cos(yaw),
                                     speed * math.sin(yaw)]),
            yaw_rate=float(ev['ego_w']), speed=speed,
            term_reason=env._term_reason,
            substeps=int(ev['substeps_taken'])))
    assert env._term_reason == 'finish' and not trunc
    assert obs['bev'].shape == (200, 200, 16)
    per_step, agg, diag = score_clip_episode(
        records, env.world._clip_map, env.world._clip_map.route,
        env.ego_sizes)
    assert len(per_step) == len(records)
    assert agg['pdms_mean'] > 0.95
    assert agg['rc'] == 1.0
    assert diag['episode_has_contact'] is False


def test_clip_world_reset_clears_scene_frame_cache():
    from worldocc.simulator.world import WorldOccBenchEnv
    for name in ('scene-0092', 'scene-0093'):
        _map(name)

    class _Meta:
        pass

    def batch(name):
        meta = _Meta()
        meta.data = {
            'occ_path': f'gts/{name}/x/labels.npz',
            'curr_to_future_ego_rt': np.tile(np.eye(4, dtype=np.float32),
                                             (40, 1, 1)),
            'occ_index': np.arange(40),
            'gt_ego_lcf_feat': np.zeros((40, 3), np.float32),
        }
        return {'img_metas': meta,
                'voxel_semantics': np.full((41, 200, 200, 16), 17, np.uint8)}

    class _DS:
        data_infos = [{'occ_path': 'gts/scene-0092/x/labels.npz',
                       'scene_token': 's1'},
                      {'occ_path': 'gts/scene-0093/x/labels.npz',
                       'scene_token': 's2'}]
    env = WorldOccBenchEnv(
        iter([batch('scene-0092'), batch('scene-0093')]), _DS(), None,
        device='cpu', traffic_mode='gt', num_actors=0, controller='ilqr',
        solver='numba', deviation_term=0, min_ep_steps=1,
        sim_backend='clip', clip_root=CACHE)
    env.reset()
    assert env.world._clip_map.id == 'scene-0092'
    env.world._frame(5)
    env.reset()
    assert env.world._clip_map.id == 'scene-0093'
    assert all(k[0] == 0 for k in env.world._clip_frame_cache)
    assert env.world._frame(5).map is env.world._clip_map

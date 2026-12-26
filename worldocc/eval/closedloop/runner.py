"""Evaluate planners against whole-clip maps, without a dataset loader."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from worldocc.simulator.clip_env import WorldOccBenchEnv, DT
from worldocc.simulator.traj_controller import GtReplayPlanner

PROTOCOL = 'worldocc-bench'
PLANNERS = ('gt', 'go-straight', 'ego-mlp', 'bev-plus', 'bev-plusplus',
            'resworld', 'resworld-bev-plan', 'ssr', 'diffusion',
            'worldengine-imitation', 'worldengine-rlft', 'occworld')


def models(args):
    name = args.planner
    if name in ('gt', 'go-straight') and args.traffic == 'recorded':
        return None, None
    import torch
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    tokenizer = None
    if args.traffic != 'recorded' or name not in ('gt', 'go-straight', 'ego-mlp', 'occworld'):
        import mmcv
        from mmcv.runner import load_checkpoint
        from mmdet3d.models import build_model
        cfg = mmcv.Config.fromfile(args.config)
        tokenizer = build_model(cfg.vqvae_cfg).cuda().eval()
        load_checkpoint(tokenizer, args.vqvae_ckpt, map_location='cuda')
    if name in ('gt', 'go-straight'):
        return None, tokenizer
    if name == 'ego-mlp':
        from worldocc.planners.simple_baselines import EgoMlpPlanner
        planner = EgoMlpPlanner()
        planner.load_state_dict(torch.load('ckpts/ego_mlp.pth', map_location='cpu'))
        planner.eval()
    elif name.startswith('bev-'):
        from worldocc.planners.bev_planner import BevPlannerClosedLoop
        planner = BevPlannerClosedLoop(name[4:])
    elif name.startswith('resworld'):
        from worldocc.planners.resworld_closedloop import ResWorldClosedLoop
        variant = 'ego_in_bev' if name == 'resworld' else 'ego_in_bev_plan'
        planner = ResWorldClosedLoop('', device='cuda:0', variant=variant)
    elif name == 'ssr':
        from worldocc.planners.ssr import SSRClosedLoop
        planner = SSRClosedLoop('ckpts/ssr/ssr.pt', device='cuda:0')
    elif name.startswith('worldengine-'):
        from worldocc.planners.vocab_planner import EgoVocabClosedLoop
        ckpt = 'rlft_train_prog' if name.endswith('rlft') else 'il_L4096_faithful'
        planner = EgoVocabClosedLoop('ckpts/ego_vocab/' + ckpt + '.pt', device='cuda:0')
    elif name == 'diffusion':
        from worldocc.planners.diffusion_planner import DiffusionPlannerClosedLoop
        planner = DiffusionPlannerClosedLoop(
            'ckpts/diffusion_planner/diffusion_planner.pt', device='cuda:0',
            plan_anchor_path=args.plan_anchor)
    else:
        from worldocc.planners.occ_world_planner import OccWorldPlanner
        planner = OccWorldPlanner(device='cuda:0')
    return planner, tokenizer


def driven_official_lcf(env, prev_vel):
    """The ego's DRIVEN 9-dim lcf in the BEV-Planner (``gt_ego_lcf_feat``)
    convention (``tools/data_converter/nuscenes_converter.py``): ``[vx, vy]``
    = the driven forward speed resolved on the ``cos(yaw + pi/2)`` axes of the
    ego's global heading, ``[2:4]`` accel (velocity diff / DT), ``[4]`` yaw
    rate, ``[5:7]`` = [length, width], ``[7]`` driven longitudinal speed,
    ``[8]`` Kappa from the driven steering (2*steer/2.588).

    Only the DRIVEN ego state is used (never ``data_infos`` / GT ego rts), so
    closed-loop BC planners receive the same proprioception interface an
    Ego-PPO/any real ego would have.  Returns ``(lcf9, (vx, vy))``; pass the
    velocity pair back as ``prev_vel`` next step for the accel terms.
    """
    w = env.world
    k = min(int(w.step_count), len(w.ego_rts) - 1)
    R = w.ego_rts[k][:2, :2]
    yaw_gt_frame = float(math.atan2(R[1, 0], R[0, 0]))
    psi = yaw_gt_frame + float(w._ego_yaw)
    v = float(getattr(w, '_velo', 0.0))
    c, s = math.cos(psi + math.pi / 2.0), math.sin(psi + math.pi / 2.0)
    vx, vy = v * c, v * s
    wrate = float(w.ego_velocity[0])
    if prev_vel is not None:
        ax = (vx - prev_vel[0]) / DT
        ay = (vy - prev_vel[1]) / DT
    else:
        ax = ay = 0.0
    steer = float(getattr(w, '_steer', 0.0))
    # Index 8 is the steering-sensor "Kappa" in the recorded LCF.  There is no
    # driven can-bus sensor, so we substitute the executed curvature from the
    # driven state (w/v0); it is fully driven and physically meaningful.
    kappa = wrate / v if v > 1e-3 else 0.0
    lcf = np.array([vx, vy, ax, ay, wrate, 4.084, 1.85, v, kappa],
                   dtype=np.float32)
    return lcf, (float(vx), float(vy))


def evaluate(env, planner, name, *, planner_view=None):
    from worldocc.metrics.clip_metrics import score_clip_episode
    obs, _ = env.reset()
    oracle = GtReplayPlanner(env)
    records, velocities = [], []
    prev = None
    w = env.world
    start = time.perf_counter()
    while not w.done:
        # Traffic, physics and scoring always retain the original Bench observation.
        policy_obs = planner_view(env) if planner_view is not None else obs
        if name == 'gt':
            plan = oracle.plan()
        elif name == 'wasd-ppo':
            plan = planner.plan(w, policy_obs, obs['cmd'])
        elif name == 'go-straight':
            v = abs(float(obs['actor_velocity'][1]))
            plan = np.column_stack((v * DT * np.arange(1, 7), np.zeros(6)))
        elif name == 'occworld':
            from .occworld import build_plan_from_obs
            raw = policy_obs if planner_view is not None else w.ego_obs()
            plan = build_plan_from_obs(env, raw, planner, 'observed', velocities)
            velocities.append(raw['actor_velocity'][1:] * DT)
        else:
            lcf, prev = driven_official_lcf(env, prev)
            cmd = obs['cmd']
            if name == 'ego-mlp':
                plan = planner.plan(np.r_[lcf[[1, 0, 2, 3, 4, 5, 6, 7, 8]], cmd])
            else:
                plan = planner.plan(policy_obs['bev_history'], lcf, cmd)
        if not np.isfinite(plan).all():
            raise ValueError('Nonfinite plan')
        if w.traffic is not None:
            w.traffic.plan(w, obs)
        obs, _, _, _, ev = env.step(plan)
        pose = ev['world_pose']
        speed = float(w._velo)
        records.append(dict(
            tick=ev['tick'], time_s=ev['tick'] * .05, world_pose=pose,
            contact=ev['collided'], contact_tick=ev['contact_tick'],
            scene_support=ev['scene_support'], coverage_margin=ev['coverage_margin'],
            world_velocity=speed * np.array([math.cos(pose[2]), math.sin(pose[2])]),
            yaw_rate=ev['ego_w'], speed=speed, term_reason=w.term_reason,
            substeps=ev['substeps_taken']))
    elapsed = time.perf_counter() - start
    live = w.traffic.history if w.traffic is not None else None
    steps, agg, diag = score_clip_episode(records, w._clip_map, w._clip_map.route,
                                          env.ego_sizes, live_boxes=live)
    sums = {key: sum(row[key] for row in steps.values())
            for key in ('nc', 'dac', 'ttc', 'c', 'pdms')}
    route = w._clip_map.route
    return dict(scene=w._clip_map.id, seconds=elapsed, term=w.term_reason,
                start_distance_m=float(np.linalg.norm(route[0] - route[-1])),
                end_distance_m=float(np.linalg.norm(w._ego_world[:2] - route[-1])),
                ticks=w._actual_tick, sums=sums, **agg, **diag,
                selections=w.traffic.selections if w.traffic else [],
                controlled_hash=w.traffic.path_hash.hexdigest() if w.traffic else None,
                interventions=w.traffic.count if w.traffic else 0)


def summarize(protocol, rows):
    if not rows or len({r['scene'] for r in rows}) != len(rows):
        raise ValueError('Expected nonempty, disjoint scene set')
    steps = sum(r['n_records'] for r in rows)
    means = {key: sum(r['sums'][key] for r in rows) / steps for key in rows[0]['sums']}
    return dict(protocol=protocol, n_ep=len(rows), n_steps=steps, **means,
                rc=np.mean([r['rc'] for r in rows]),
                worldocc_score=100 * np.mean([r['driving_score'] for r in rows]),
                finish_episodes=sum(r['term'] == 'finish' for r in rows),
                contact_episodes=sum(r['episode_has_contact'] for r in rows),
                support_episodes=sum(r['scene_support'] for r in rows),
                interventions=sum(r['interventions'] for r in rows),
                scenes=rows)


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip-root', type=Path, default=Path.home()/'.cache/worldocc-bench/maps')
    ap.add_argument('--planner', choices=PLANNERS, default='gt')
    ap.add_argument('--traffic', choices=['recorded', 'normal', 'adversarial'], default='recorded')
    ap.add_argument('--schedule', choices=['spatial', 'temporal'], default='spatial')
    ap.add_argument('--k', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--config', default='configs/world_model/ii_policy.py')
    ap.add_argument('--vqvae-ckpt', default='ckpts/scene_tokenizer_4f.pth')
    ap.add_argument('--plan-anchor', default='ckpts/diffusion_planner/kmeans_plan_6.npy')
    ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--n-scenes', type=int)
    ap.add_argument('--combine', type=Path, nargs='+')
    ap.add_argument('--out-json', type=Path)
    args = ap.parse_args()
    if args.combine:
        chunks = [json.loads(p.read_text()) for p in args.combine]
        protocol = chunks[0]['protocol']
        if protocol['version'] != PROTOCOL or any(c['protocol'] != protocol for c in chunks):
            raise ValueError('Mixed protocols, planners, seeds or map sets')
        rows = [r for c in chunks for r in c['scenes']]
    else:
        maps = sorted(args.clip_root.glob('scene-*.wmap'))
        if args.skip < 0 or (args.n_scenes is not None and args.n_scenes <= 0):
            ap.error('Invalid scene slice')
        paths = maps[args.skip:][:args.n_scenes]
        if not paths or (args.n_scenes and len(paths) != args.n_scenes):
            ap.error('Missing clip maps for requested slice under ' + str(args.clip_root))
        protocol = dict(version=PROTOCOL, planner=args.planner, traffic=args.traffic,
                        seed=args.seed, decision_hz=2, physics_hz=20,
                        maps=hashlib.sha256('\n'.join(p.name for p in maps).encode()).hexdigest())
        np.random.seed(args.seed)
        planner, tokenizer = models(args)
        traffic = None
        if args.traffic != 'recorded':
            from .learned_traffic import LearnedTraffic
            traffic = LearnedTraffic(args.traffic, args.schedule, args.k, args.seed)
            protocol.update(schedule=args.schedule, k=args.k)
        env = WorldOccBenchEnv(iter(dict(clip_map_path=p) for p in paths),
                               tokenizer=tokenizer, traffic=traffic, device='cuda:0')
        rows = []
        for path in paths:
            row = evaluate(env, planner, args.planner)
            row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row)
            print(row['scene'], row['term'], row['ticks'], row['interventions'], flush=True)
    result = summarize(protocol, rows)
    print(json.dumps({k: v for k, v in result.items() if k != 'scenes'}, allow_nan=False))
    if args.out_json:
        args.out_json.parent.mkdir(exist_ok=True, parents=True)
        tmp = args.out_json.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(result, allow_nan=False) + '\n')
        tmp.replace(args.out_json)

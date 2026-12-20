"""Seeded whole-clip takeovers using frozen BC or PPO actor policies."""
import hashlib
import math

import gymnasium as gym
import numpy as np

from worldocc.simulator.clip_drive import Intervention, _actor_box
from worldocc.simulator.clip_map import TrafficAgent, wrap_angle
from worldocc.simulator.clip_world import yaw_to_quaternion

CAP = {2: 3., 3: 4., 4: 6., 5: 2.5, 6: 3., 7: 1.5, 9: 4., 10: 4.}
WEIGHTS = {
    'normal': 'ckpts/actor_policy/bc_collision_20s_deform_20260911_172824/bc_policy.zip',
    'adversarial': 'ckpts/actor_policy/singleppo_collision_20s_uniform_20260830_170704/best_model.zip',
}


class _SpaceProxy(gym.Env):
    """Minimal env stand-in carrying only observation/action spaces.

    SB3 needs an env object to size the policy heads; the actor policy uses the
    actor's spaces (2-dim action), not the ego env's 6-waypoint action space.
    Never stepped — only used at construction.
    """

    def __init__(self, observation_space, action_space):
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, seed=None, options=None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError


def load_actor_policy(ckpt, device='cuda:0'):
    """Reconstruct an SB3 PPO actor policy from a training zip.

    The zip stores the exact architecture (feature-extractor class + kwargs,
    net_arch) and the policy state dict.  The full ``PPO.load()`` path fails on
    the optimizer param-group restore (a torch/SB3 artifact) even though the
    policy tensors load cleanly; evaluation (deterministic rollout) never needs
    the optimizer / rollout buffers, so only the policy is restored.
    """
    from stable_baselines3 import PPO as _PPO
    from stable_baselines3.common.save_util import load_from_zip_file as _load_zip
    _o1, _o2, _ = _load_zip(ckpt, device=device)
    _model_data = _o1 if 'policy_kwargs' in _o1 else _o2
    _sd = _o1['policy'] if 'policy' in _o1 else _o2['policy']
    model = _PPO(
        'MultiInputPolicy',
        _SpaceProxy(_model_data['observation_space'],
                    _model_data['action_space']),
        policy_kwargs=_model_data['policy_kwargs'],
        learning_rate=_model_data['learning_rate'],
        n_steps=_model_data['n_steps'],
        batch_size=_model_data['batch_size'],
        n_epochs=_model_data['n_epochs'],
        gamma=_model_data['gamma'],
        gae_lambda=_model_data['gae_lambda'],
        clip_range=_model_data['clip_range'],
        ent_coef=_model_data['ent_coef'],
        vf_coef=_model_data['vf_coef'],
        max_grad_norm=_model_data['max_grad_norm'],
        verbose=0)
    # The earlier deform checkpoint predates the status-only ablation.
    # Never leave any parameter on the active inference path uninitialized.
    missing, extra = model.policy.load_state_dict(_sd, strict=False)
    inactive = getattr(model.policy.features_extractor, 'bev_mode', '') == 'deform'
    if extra or any(not inactive or '.status_head.' not in key for key in missing):
        raise ValueError(f'Incompatible policy. Missing {missing}, extra {extra}')
    model.policy.set_training_mode(False)
    model.num_timesteps = _model_data['num_timesteps']
    return model


class LearnedTraffic:
    def __init__(self, mode, schedule, k, seed, policy=None):
        if schedule not in ('spatial', 'temporal') or k not in (
                (1, 2, 4) if schedule == 'spatial' else (1, 2, 4, 8, 16)):
            raise ValueError('Invalid intervention schedule or actor count')
        self.policy = policy if policy is not None else load_actor_policy(WEIGHTS[mode])
        self.schedule, self.k, self.seed = schedule, k, seed

    def reset(self, level):
        self.edit = Intervention(level)
        self.agents = self.edit.agents
        self.timeline = level['timeline']
        self.history = {}
        self.count = 0
        self.selections = []
        self.path_hash = hashlib.sha256()
        m = level['map']
        # Match the same candidate identities across planners and policies.
        key = ('%s/%s' % (m.id, self.seed)).encode()
        rng = np.random.RandomState(int(hashlib.sha256(key).hexdigest()[:8], 16))
        anchors = rng.permutation(np.arange(1, len(m.route)-1))
        anchors = sorted(anchors[:1 if self.schedule == 'spatial' else self.k])
        selected = set()
        self.slots = {}
        for step in anchors:
            tick = int(step)*10
            options = []
            for tid, actor in self.timeline[tick].items():
                if tid in selected or actor.label not in CAP:
                    continue
                if tid not in self.timeline[tick-1] or tid not in self.timeline[tick+1]:
                    continue
                d = np.linalg.norm(m.route[step] - actor.box[:2])
                if 2.5 < d <= CAP[actor.label]*6:
                    options.append(tid)
            rng.shuffle(options)
            chosen = options[:self.k if self.schedule == 'spatial' else 1]
            self.slots[tick] = chosen
            selected.update(chosen)

    def plan(self, world, obs):
        tick = world._actual_tick
        for tid in self.slots.get(tick, []):
            a = self.timeline[tick][tid]
            x, y, yaw, length, width = a.box
            prev = self.timeline[tick-1][tid].box
            speed = np.linalg.norm(a.box[:2] - prev[:2]) * 20
            spec = dict(track=tid, label=a.label, size=[width, length],
                        start=tick//10, intervals=world.max_steps-tick//10, body=a.body)
            agent = TrafficAgent(spec, np.array([x, y, yaw, speed]))
            agent.rate = wrap_angle(yaw-prev[2])*20
            self.agents.append(agent)
            self.selections.append([int(tick), int(tid)])
            self.count += 1
        if not self.agents:
            return
        x, y, yaw = world._ego_world
        c, s = math.cos(yaw), math.sin(yaw)
        poses, velocities, sizes, classes = [], [], [], []
        for agent in self.agents:
            u, v, a, speed = agent.pose
            angle = wrap_angle(a-yaw)
            poses.append(np.r_[c*(u-x)+s*(v-y), c*(v-y)-s*(u-x), yaw_to_quaternion(angle)])
            velocities.append([agent.rate, speed*math.cos(angle), speed*math.sin(angle)])
            body = agent.w['body']
            height = (np.ptp(np.asarray(body)[:, 2])+1)*.4 if len(body) else 1.6
            sizes.append([*agent.w['size'], height])
            classes.append([agent.w['label']])
        batch = {k: np.repeat(obs[k][None], len(self.agents), axis=0)
                 for k in ('bev', 'bev_history') if k in self.policy.observation_space.spaces}
        batch.update(actor_pose=np.asarray(poses, np.float32),
                     actor_velocity=np.asarray(velocities, np.float32),
                     actor_sizes=np.asarray(sizes, np.float32),
                     actor_class=np.asarray(classes, np.int64))
        batch = {key: batch[key] for key in self.policy.observation_space.spaces}
        actions, _ = self.policy.predict(batch, deterministic=True)
        if actions.shape != (len(self.agents), 2) or not np.isfinite(actions).all():
            raise ValueError('Invalid actor policy output')
        for agent, action in zip(self.agents, actions):
            du, dv = np.clip(action, -1, 1)*CAP[agent.w['label']]
            agent.target = agent.pose[:2] + [c*du-s*dv, s*du+c*dv]

    def advance(self, tick, ego):
        self.edit.advance(tick, ego, 'learned')
        ids = {a.w['track'] for a in self.agents}
        boxes = [a.box for tid, a in self.timeline[tick+1].items() if tid not in ids]
        for a in self.agents:
            a.rate = wrap_angle(a.pose[2] - a.previous[2])*20
            boxes.append(_actor_box(a, a.pose))
            self.path_hash.update(a.pose.astype("<f8").tobytes())
        self.history[tick+1] = boxes

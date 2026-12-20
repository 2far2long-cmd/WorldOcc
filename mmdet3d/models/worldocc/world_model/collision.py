import torch

FREE_CLS = 17
ROAD_CLS = {11, 13}

CLASS_BOX = {
    1: (0.5, 2.5),    # barrier
    2: (0.6, 1.8),    # bicycle
    3: (3.0, 12.0),   # bus
    4: (1.9, 4.5),    # car
    5: (2.5, 6.0),    # construction_vehicle
    6: (0.8, 2.2),    # motorcycle
    7: (0.7, 0.7),    # pedestrian
    8: (0.4, 0.4),    # traffic_cone
    9: (2.7, 14.0),   # trailer
    10: (2.7, 10.0),  # truck
}
EGO_BOX = (1.85, 4.084)
MAX_SPEED = {4: 30.0, 10: 25.0, 3: 20.0, 7: 5.0, 2: 8.0, 6: 20.0}


def _get_ego_voxel_mask(H=200, W=200, voxel_size=0.4, ego_w=1.85, ego_l=4.084):
    half_w = int(ego_w / 2 / voxel_size) + 1
    half_l = int(ego_l / 2 / voxel_size) + 1
    cx, cy = W // 2, H // 2
    xs = torch.arange(max(0, cx - half_l), min(W, cx + half_l + 1))
    ys = torch.arange(max(0, cy - half_w), min(H, cy + half_w + 1))
    xx, yy = torch.meshgrid(xs, ys, indexing='ij')
    return xx, yy


_EGO_XX, _EGO_YY = _get_ego_voxel_mask()


def check_collision(occupancy):
    if isinstance(occupancy, torch.Tensor):
        patch = occupancy[_EGO_XX.to(occupancy.device), _EGO_YY.to(occupancy.device), :]
        road_free = torch.tensor(list(ROAD_CLS | {FREE_CLS}), device=occupancy.device)
        collision_mask = ~torch.isin(patch, road_free)
        collision_count = collision_mask.sum().item()
    else:
        import numpy as np
        patch = occupancy[_EGO_XX.numpy(), _EGO_YY.numpy(), :]
        collision_mask = ~np.isin(patch, list(ROAD_CLS | {FREE_CLS}))
        collision_count = collision_mask.sum()
    total = patch.numel() if isinstance(patch, torch.Tensor) else patch.size
    ratio = collision_count / total if total > 0 else 0.0
    return ratio > 0.03, ratio


def check_offroad(occupancy):
    _, ratio = check_collision(occupancy)
    return ratio > 0.8, ratio


def get_actor_radius(cls_id):
    w, l = CLASS_BOX.get(int(cls_id), (1.0, 1.0))
    return max(w, l) / 2


def check_actor_collision(pos, cls_id):
    r_actor = get_actor_radius(cls_id)
    r_ego = max(EGO_BOX) / 2
    dist = torch.norm(pos, dim=-1)
    return dist < (r_actor + r_ego) * 0.7


def check_actor_actor_collision(pos1, cls_id1, pos2, cls_id2):
    r1 = get_actor_radius(cls_id1)
    r2 = get_actor_radius(cls_id2)
    dist = torch.norm(pos1 - pos2, dim=-1)
    return dist < (r1 + r2) * 0.7


def check_physics(delta, cls_id, dt=0.5):
    speed = torch.norm(delta, dim=-1) / dt
    max_s = MAX_SPEED.get(int(cls_id), 15.0)
    return speed > max_s * 1.5


def is_offroad(pos, radius=35.0):
    return torch.norm(pos, dim=-1) > radius


# Classes that are NOT subject to off-road checks (pedestrians, bicycles, etc.)
OFFROAD_EXEMPT_CLS = {2, 7, 8}


def is_offroad_roadmask(pos, road_mask, cls_ids=None, valid_mask=None):
    """Check if positions are off-road using a precomputed road mask.

    pos: [B, ..., 2] or [*, 2] meters in ego frame
    road_mask: [B, 200, 200] or [200, 200] bool (True=drivable)
    cls_ids: [B, ...] or [*] class labels (optional).  Classes in
             OFFROAD_EXEMPT_CLS always return False (not off-road).
    valid_mask: [B, ...] bool (optional). If given, only positions
                where True are considered; False positions return False.
    Returns: [B, ...] or [*] bool — True = off-road

    NOTE: road_mask convention is [row, col] = [y, x].  pos is (x, y).
    """
    if road_mask.ndim == 2:
        road_mask = road_mask.unsqueeze(0).expand(pos.shape[0], -1, -1)

    *batch_dims, _ = pos.shape  # [B, ...]
    B = batch_dims[0]
    rest = batch_dims[1:]
    N = 1
    for d in rest:
        N *= d

    pos_f = pos.reshape(B, N, 2)
    rm_f = road_mask.reshape(B, 40000)

    grid = ((pos_f + 40) / 0.4).long()
    inside = (grid[..., 0] >= 0) & (grid[..., 0] < 200) & \
             (grid[..., 1] >= 0) & (grid[..., 1] < 200)
    idx = grid[..., 1].clamp(0, 199) * 200 + grid[..., 0].clamp(0, 199)

    drivable = rm_f.gather(1, idx).bool() & inside
    offroad = ~drivable
    offroad = offroad.reshape(*batch_dims)

    if cls_ids is not None:
        exempt = torch.zeros_like(offroad, dtype=torch.bool)
        for c in OFFROAD_EXEMPT_CLS:
            exempt = exempt | (cls_ids.reshape(*batch_dims) == c)
        offroad = offroad & ~exempt

    if valid_mask is not None:
        offroad = offroad & valid_mask.reshape(*batch_dims)

    return offroad


def _rot_mat_2d(yaw):
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    return torch.stack([c, -s, s, c], dim=-1).reshape(*yaw.shape, 2, 2)


def _get_obb_dims(cls_ids, device, dtype, bboxes=None):
    if bboxes is not None:
        return bboxes[..., 1] / 2, bboxes[..., 0] / 2  # hw=w/2, hl=l/2
    hw_list = [(0., 0.)] + [v for v in CLASS_BOX.values()]
    hw = torch.tensor([v[0] for v in hw_list], device=device, dtype=dtype)
    hl = torch.tensor([v[1] for v in hw_list], device=device, dtype=dtype)
    return hw[cls_ids.long()] / 2, hl[cls_ids.long()] / 2


def _obb_axis_overlap(c1, hw1, hl1, R1, c2, hw2, hl2, R2, ax):
    p1 = (c1 * ax).sum(-1)
    p2 = (c2 * ax).sum(-1)
    e1 = (hw1 * (R1[..., 0] * ax).sum(-1).abs()
          + hl1 * (R1[..., 1] * ax).sum(-1).abs())
    e2 = (hw2 * (R2[..., 0] * ax).sum(-1).abs()
          + hl2 * (R2[..., 1] * ax).sum(-1).abs())
    return (p1 - p2).abs() < (e1 + e2)


def obb_ego_collision(pos, yaw, cls_ids, bboxes=None, ego_hw=EGO_BOX[0]/2, ego_hl=EGO_BOX[1]/2,
                      valid_mask=None):
    """OBB collision between ego (origin, yaw=0) and actors.

    pos: [..., 2]
    yaw: [...] (scalar yaw per actor)
    cls_ids: [...]
    bboxes: [..., 2] optional GT (width, length)
    valid_mask: [..., ] bool (optional). Positions where False return no collision.
    Returns: [...] bool — True = collision
    """
    a_hw, a_hl = _get_obb_dims(cls_ids, pos.device, pos.dtype, bboxes=bboxes)
    R_a = _rot_mat_2d(yaw)

    overlap = True
    # 4 SAT axes: ego-x, ego-y, actor-local-x, actor-local-y
    ex = torch.tensor([1., 0.], device=pos.device, dtype=pos.dtype)
    ey = torch.tensor([0., 1.], device=pos.device, dtype=pos.dtype)
    for ax in [ex.expand_as(pos), ey.expand_as(pos), R_a[..., 0], R_a[..., 1]]:
        o = _obb_axis_overlap(
            torch.zeros_like(pos), ego_hw, ego_hl, _rot_mat_2d(torch.zeros_like(yaw)),
            pos, a_hw, a_hl, R_a, ax)
        overlap = overlap & o
    if valid_mask is not None:
        overlap = overlap & valid_mask
    return overlap


def obb_actor_collision(pos, yaw, cls_ids, bboxes=None, valid_mask=None):
    """OBB-OBB collision between actors.

    pos: [..., na, 2]
    yaw: [..., na]
    cls_ids: [..., na]
    bboxes: [..., na, 2] optional GT (width, length)
    valid_mask: [..., na] bool (optional). Positions where False return no collision.
    Returns: [..., na, na] bool — [i, j] = True if actor i collides with actor j
    """
    orig_shape = pos.shape[:-2]
    na = pos.shape[-2]
    pos_f = pos.reshape(-1, na, 2)
    yaw_f = yaw.reshape(-1, na)
    cls_f = cls_ids.reshape(-1, na)
    B = pos_f.shape[0]
    bboxes_f = bboxes.reshape(-1, na, 2) if bboxes is not None else None

    a_hw, a_hl = _get_obb_dims(cls_f, pos.device, pos.dtype, bboxes=bboxes_f)
    R_a = _rot_mat_2d(yaw_f)

    pi = pos_f.unsqueeze(-2).expand(-1, -1, na, -1)
    pj = pos_f.unsqueeze(-3).expand(-1, na, -1, -1)
    hwi = a_hw.unsqueeze(-1).expand(-1, -1, na)
    hli = a_hl.unsqueeze(-1).expand(-1, -1, na)
    hwj = a_hw.unsqueeze(1).expand(-1, na, -1)
    hlj = a_hl.unsqueeze(1).expand(-1, na, -1)
    Ri = R_a.unsqueeze(-3).expand(-1, -1, na, -1, -1)
    Rj = R_a.unsqueeze(1).expand(-1, na, -1, -1, -1)

    overlap = torch.ones(B, na, na, dtype=torch.bool, device=pos.device)
    for ax in [Ri[..., 0], Ri[..., 1], Rj[..., 0], Rj[..., 1]]:
        o = _obb_axis_overlap(pi, hwi, hli, Ri, pj, hwj, hlj, Rj, ax)
        overlap = overlap & o

    result = overlap.reshape(*orig_shape, na, na).bool()
    if valid_mask is not None:
        vm = valid_mask.reshape(*orig_shape, na)
        result = result & vm.unsqueeze(-1) & vm.unsqueeze(-2)
    return result
    tri = torch.triu(torch.ones(na, na, dtype=torch.bool, device=pos.device), diagonal=1)
    return result & tri

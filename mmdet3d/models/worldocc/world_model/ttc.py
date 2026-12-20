import torch


def calculate_ttc(pos, vel_rel):
    """Compute TTC (time-to-collision) between ego (origin) and each actor.

    pos:     [..., 2]  actor positions in ego frame (meters)
    vel_rel: [..., 2]  actor velocities relative to ego (m/s)

    Returns: [..., ]   TTC in seconds (inf if not approaching)
    """
    dist = torch.norm(pos, dim=-1)
    range_rate = (pos * vel_rel).sum(dim=-1) / (dist + 1e-7)
    ttc = torch.full_like(dist, float('inf'))
    mask = range_rate < -0.01
    ttc[mask] = -dist[mask] / range_rate[mask]
    return ttc

"""Conservative per-instance separation. No dataset IDs are written to the map."""

from collections import defaultdict

import numpy as np

VEHICLES = (3, 4, 5, 9, 10)


def stationary(path):
    # Local HUGSIM++ data/nusc/utils.py uses a 0.50 m per-axis standard deviation.
    # Also reject brief sightings, fragmented tracks, slow drift and turns.
    t, x, y, a, inside = np.asarray(path).T
    xy = np.stack((x, y), axis=1)
    return (
        inside.sum() >= 7
        and np.all(np.diff(t) == 1)
        and np.all(np.std(xy, axis=0, ddof=1) <= 0.50)
        and np.linalg.norm(np.ptp(xy, axis=0)) <= 0.8
        and np.ptp(np.unwrap(a)) <= 0.12
    )


def separate(scene, meta, frames, world_point, actors=True, infos=None):
    controlled = {t for t, _ in scene.windows.values()}
    paths = defaultdict(list)
    for k, boxes in enumerate(scene.tracks):
        for t, (x, y, a, w, length, label) in boxes.items():
            if label in VEHICLES and t not in controlled:
                paths[t].append(
                    (
                        k,
                        *world_point(scene, k, (x, y)),
                        a + meta["yaw"][k],
                        max(abs(x), abs(y)) < 40,
                    )
                )
    candidates = {t for t, path in paths.items() if stationary(path)}
    # For each label voxel, assign at most one owner. Overlaps with non-parked
    # boxes are kept in the frame layer, including all intervention targets.
    assignments = defaultdict(list)
    for k, boxes in enumerate(scene.tracks):
        i, j, z = np.nonzero(np.isin(frames[k], VEHICLES))
        labels = frames[k, i, j, z]
        owner = np.full(len(i), -1)
        for n, (t, (x, y, a, w, length, label)) in enumerate(boxes.items()):
            if label not in VEHICLES:
                continue
            dx, dy = (i - 99.5) * 0.4 - x, (j - 99.5) * 0.4 - y
            c, s = np.cos(a), np.sin(a)
            mask = (
                (labels == label)
                & (abs(dx * c + dy * s) <= length / 2 + 0.4)
                & (abs(dy * c - dx * s) <= w / 2 + 0.4)
            )
            owner[mask] = np.where(owner[mask] == -1, n, -2)
        for n, t in enumerate(boxes):
            if t in candidates:
                indices = np.flatnonzero(owner == n)
                if indices.size:
                    assignments[t].append((k, i[indices], j[indices], z[indices]))
    parked = {
        t
        for t, hits in assignments.items()
        if sum(len(i) >= 4 for k, i, j, z in hits) >= 3
    }
    mask = np.zeros_like(frames, dtype=bool)
    for token in parked:
        for indices in assignments[token]:
            mask[indices] = True
    assert not parked.intersection(controlled)
    # The map marker, like the parked geometry, now lives in world coordinates.
    meta["parked"] = [
        np.median(np.asarray(paths[t])[:, 1:3], axis=0).round(2).tolist()
        for t in sorted(parked)
    ]
    if actors:
        from .actors import reconstruct

        return mask, reconstruct(scene, meta, frames, parked, mask, infos)
    return mask

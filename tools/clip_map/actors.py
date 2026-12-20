"""Clip-local actor poses and body templates. Dataset IDs stay in memory only."""

from collections import defaultdict

import numpy as np


def reconstruct(scene, meta, frames, parked, mask, infos):
    if infos is not None:
        from worldocc.simulator.scene_sampling import _boxes

    # Keep native 10 Hz boxes for Waymo, including objects that are never
    # centred in a 2 Hz OCC frame. World time is in 50 ms simulation ticks.
    stride = scene.hz // 2
    steps = 20 // scene.hz
    selected = {t: i for i, (t, _) in enumerate(scene.windows.values())}
    paths = defaultdict(list)
    for j, info in enumerate(infos if infos is not None else scene.tracks):
        k, sub = divmod(j, stride)
        pose = np.linalg.inv(scene.native_frames[j]) if sub else None
        boxes = _boxes(info) if infos is not None else info.items()
        for token, (x, y, a, width, length, label) in boxes:
            if token in parked or min(width, length) <= 0:
                continue
            if sub:
                u, v = (pose @ [x, y, 0, 1])[:2]
                yaw = a + np.arctan2(pose[1, 0], pose[0, 0])
            else:
                matrix = scene.frames[k]
                u, v = matrix[:2, :2].T @ (np.array([x, y]) - matrix[:2, 3])
                yaw = a + meta["yaw"][k]
            paths[token, label].append((steps * j, u, v, yaw, length, width))

    # Assign each non-parked voxel once. Prefer a box interior over another
    # object's padded fringe. Leave unassociated traffic in the residual layer.
    moved = np.zeros_like(mask)
    templates = {}
    for k, boxes in enumerate(scene.tracks):
        i, j, z = np.nonzero(np.isin(frames[k], (2, 3, 4, 5, 6, 7, 9, 10)) & ~mask[k])
        labels = frames[k, i, j, z]
        owner = np.full(len(i), -1)
        cost = np.full(len(i), np.inf)
        for n, (token, (x, y, a, w, length, label)) in enumerate(boxes.items()):
            if (token, label) not in paths:
                continue
            dx, dy = (i - 99.5) * 0.4 - x, (j - 99.5) * 0.4 - y
            c, s = np.cos(a), np.sin(a)
            dist = np.maximum(
                abs(c * dx + s * dy) - length / 2, abs(c * dy - s * dx) - w / 2
            )
            use = (labels == label) & (dist <= 0.4) & (dist < cost)
            owner[use], cost[use] = n, dist[use]
        for n, (token, (x, y, a, w, length, label)) in enumerate(boxes.items()):
            keep = owner == n
            if not keep.any():
                continue
            key = token, label
            moved[k, i[keep], j[keep], z[keep]] = True
            # Use the most complete observation, without accumulating the
            # yaw/quantization errors of repeated splats from different frames.
            if keep.sum() <= len(templates.get(key, ())):
                continue
            dx, dy = (i[keep] - 99.5) * 0.4 - x, (j[keep] - 99.5) * 0.4 - y
            c, s = np.cos(a), np.sin(a)
            templates[key] = [
                [float(u), float(v), int(h)]
                for u, v, h in zip(
                    np.round(c * dx + s * dy, 3), np.round(c * dy - s * dx, 3), z[keep]
                )
            ]

    actors = []
    next_id = len(selected)
    for key, samples in paths.items():
        token, label = key
        body = templates.get(key, [])
        if not body and not any(
            b[0] - a[0] == steps for a, b in zip(samples, samples[1:])
        ):
            continue  # no shape evidence and no continuous track
        index = selected.get(token)
        if index is None:
            index = next_id
            next_id += 1
        length, width = np.median(np.asarray(samples)[:, 4:], axis=0).round(3).tolist()
        # Positions are measured, including outside the moving crop. Never
        # export raw tokens or use the ego trajectory to retime an actor.
        path = [[t, *np.round([x, y, a], 5).tolist()] for t, x, y, a, _, _ in samples]
        actors.append(
            dict(id=index, label=int(label), size=[length, width], body=body, path=path)
        )
    assert set(selected.values()) <= {actor["id"] for actor in actors}
    meta["actors"] = actors
    meta["actorStep"] = steps
    del meta["traffic"]
    return moved


def restrict_to_map(meta, origin, seen):
    """Keep supported poses and adjacent endpoints needed for interpolation."""
    retained = []
    for actor in meta["actors"]:
        path = actor["path"]
        xy = np.asarray(path)[:, 1:3]
        radius = int(np.ceil(np.linalg.norm(actor["size"]) / 0.8))
        keep = set()
        for j, (i, k) in enumerate(np.floor(xy / 0.4).astype(int) - origin):
            if i + radius < 0 or k + radius < 0:
                continue
            if seen[
                max(0, i - radius) : i + radius + 1, max(0, k - radius) : k + radius + 1
            ].any():
                keep.update((j - 1, j, j + 1))
        if keep:
            actor["path"] = [p for j, p in enumerate(path) if j in keep]
            retained.append(actor)
    meta["actors"] = retained

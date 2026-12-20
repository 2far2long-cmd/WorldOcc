"""End-to-end adapter fixtures with no licensed data."""
import json
import pickle

import numpy as np
import pytest

from tools.clip_map import nuplan, waymo
from tools.clip_map.assets import inspect
from tools.clip_map.build_bench import build_scene


def test_native_waymo(tmp_path):
    source = tmp_path/'validation'/'007'
    source.mkdir(parents=True)
    rows = []
    for k in range(6):
        pose = np.eye(4)
        pose[0, 3] = k*.4
        label = np.full((200, 200, 16), 23, np.uint8)
        label[:, :, 1] = 13
        np.savez_compressed(source/f'{k:03d}_04.npz', voxel_label=label, ego2global=pose)
        ann = dict(name=['Car'], location=[[8, 1, 0]], rotation_y=[0.],
                   dimensions=[[4., 1.6, 1.8]])
        rows.append(dict(image=dict(image_idx=7000+k), annos=ann,
                         calib=dict(Tr_velo_to_cam=np.eye(4), R0_rect=np.eye(4))))
    path = tmp_path/'meta.pkl'
    path.write_bytes(pickle.dumps(rows))
    archive = tmp_path/'waymo-007.npz'
    waymo.export(tmp_path, 7, path, archive)
    build_scene((archive, tmp_path, 12))
    info = inspect(archive.with_suffix('.wmap'))
    assert info['duration'] == .5 and info['tracks'] == 1


def test_nuplan_join(tmp_path):
    rows = []
    for i in range(4):
        pose = np.eye(4)
        pose[0, 3] = 2*i
        rows.append(dict(token=str(i), sample_prev=str(i-1), sample_next=str(i+1),
                         timestamp=i*500000, lidar2ego=np.eye(4), ego2global=pose,
                         anns=dict(track_tokens=[], gt_boxes=[], gt_names=[])))
        grid = np.zeros((200, 200, 16), np.uint8)
        grid[:, :, 5] = 12
        np.savez_compressed(tmp_path/f'{i}.npz', occ=grid)
    path = tmp_path/'log.pkl'
    path.write_bytes(pickle.dumps(rows))
    archive = tmp_path/'nuplan-001.npz'
    nuplan.export(path, tmp_path, 0, 4, archive)
    nuplan.build(archive, 'nuplan-001', tmp_path)
    assert inspect(archive.with_suffix('.wmap'))['duration'] == 1.5
    rows[0]['sample_next'] = 'broken'
    path.write_bytes(pickle.dumps(rows))
    with pytest.raises(ValueError, match='Broken sample chain'):
        nuplan.export(path, tmp_path, 0, 4, archive)


def test_local_inventory(tmp_path):
    from tools.clip_map.bundle import stage, verify
    path = tmp_path / "scene-0001.npz"
    grids = np.full((3, 200, 200, 16), 17, np.uint8)
    grids[:, :, :, 1] = 11
    ann = dict(ego_from_sensor=np.eye(4).tolist(), instance_tokens=[],
               gt_boxes=[], gt_names=[])
    np.savez_compressed(path, scene=path.stem, ref=grids, rt=np.stack([np.eye(4)]*2),
                        annotations=json.dumps([ann]*3))
    build_scene((path, tmp_path, 16))
    src = path.with_suffix(".wmap")
    dest = tmp_path / "out"
    args = (dest, "nuscenes", "test", "synthetic", "fixture", "test")
    for wrong in ([src, src], [path], [tmp_path/"waymo-001.wmap"]):
        with pytest.raises(ValueError):
            stage(wrong, *args)
    assert stage([src], *args) == verify(dest) == 1
    with pytest.raises(FileExistsError):
        stage([src], *args)
    (dest / "extra.pkl").touch()
    with pytest.raises(ValueError, match="extra"):
        verify(dest)
    (dest / "extra.pkl").unlink()
    with (dest / src.name).open("ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="differs"):
        verify(dest)

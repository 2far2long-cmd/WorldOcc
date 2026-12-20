"""ResWorld-Occ, ego-in-BEV row (bev-planner-family ego-status convention).

Ego status = the official 9-dim ego-lcf (``gt_ego_lcf_feat``), fed through the
head's BEV SE-modulation branch (``ego_status_dim=9``, ``ego_status_in_bev``)
-- the ego-in-BEV analogue of ``bev_planner.ego_in_bev``.  No ego-lcf concat in
the planner decoders (``ego_lcf_feat_idx=None``).  At closed-loop inference the
env supplies the DRIVEN lcf (never the recorded can-bus / GT ego state).
"""
_base_ = ['resworld_occ.py']

model = dict(
    ego_lcf_feat_idx=None,
    pts_bbox_head=dict(
        ego_lcf_feat_idx=None,
        ego_status_dim=9,       # official 9-dim ego-lcf as the ego status
        ego_status_in_bev=True,  # ego-in-BEV (SE over the fused BEV)
    ),
)

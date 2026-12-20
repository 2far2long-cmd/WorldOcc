"""ResWorld-Occ, ego-in-BEV/Plan row (bev-planner-family ego-status convention).

Ego status = the official 9-dim ego-lcf (``gt_ego_lcf_feat``), fed through BOTH
injection points the bev-planner rows formalise:
  * ego-in-BEV: ``ego_status_dim=9``, ``ego_status_in_bev=True`` (SE-modulated
    fused BEV, the head's canbus branch re-fed with the lcf);
  * ego-in-Plan: ``ego_lcf_feat_idx=[0..8]`` concat in the init/refined
    trajectory decoders.
At closed-loop inference the env supplies the DRIVEN lcf (never the recorded
can-bus / GT ego state).
"""
_base_ = ['resworld_occ.py']

model = dict(
    ego_lcf_feat_idx=list(range(9)),
    pts_bbox_head=dict(
        ego_lcf_feat_idx=list(range(9)),
        ego_status_dim=9,       # official 9-dim ego-lcf as the ego status
        ego_status_in_bev=True,  # ego-in-BEV (SE over the fused BEV)
    ),
)

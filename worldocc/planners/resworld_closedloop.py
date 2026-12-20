"""Closed-loop wrapper for the ResWorld-Occ planner baseline.

Feeds the faithful ResWorld head with the 3-frame [curr, prev1, prev2]
tokenizer-latent context from the env obs at its native 128-dim embedding (no
projection), the DRIVEN ego-lcf (9-dim, the bev-planner-family ego-status
convention) and the route command, and returns the commanded-mode cumulative
plan in the env frame (x forward, y left).  The wrapper interface is identical
to BevPlannerClosedLoop (``plan(bev_history, lcf, command)``) so it plugs into
the shared closed-loop runner and the bev-planner driven-proprioception branch.
"""
import os

import numpy as np

from worldocc.planners.resworld_occ import (
    ResWorldOccPlanner, DEFAULT_VARIANT, VARIANTS, default_ckpt)


class ResWorldClosedLoop:
    def __init__(self, ckpt='', device='cuda:0', variant=DEFAULT_VARIANT):
        if variant not in VARIANTS:
            raise ValueError('unknown ResWorld-Occ variant %r '
                             '(have %s)' % (variant, VARIANTS))
        self.variant = variant
        # RESWORLD_USE_INIT=1 executes the pre-refinement prior trajectory
        # (no temporal-residual future-BEV refinement) -- used to isolate the
        # TR-World/FGTR refinement's behaviour in the closed loop.
        self.which = ('init' if os.environ.get('RESWORLD_USE_INIT') == '1'
                      else 'final')
        self.planner = ResWorldOccPlanner(ckpt or default_ckpt(variant),
                                          device=device, variant=variant)

    def plan(self, bev_history, lcf, command):
        # bev_history [5,128,50,50] (oldest..current) -> [curr, prev1, prev2]
        ctx = np.asarray(bev_history)[-3:][::-1]
        return self.planner.predict(ctx, lcf, command, which=self.which)

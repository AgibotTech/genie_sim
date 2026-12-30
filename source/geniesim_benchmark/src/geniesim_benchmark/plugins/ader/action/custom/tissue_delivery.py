# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# License: Mozilla Public License, v. 2.0
"""Support on the recessed tray at the instant of WBC delivery."""

import numpy as np

from ..common_actions import ActionEvent
from ..policy_dispatch_budget import PolicyDispatchBudget
from .opening_geometry import affine_pose
from .precise_geometry import coverage, transformed

# Metres in the two Aligned.usda /entity frames (Y up). The tray's flat
# interior ends at the sloped sides. Its rim is about 30 mm above this plane.
_TRAY_FLOOR = np.array([[x, -0.01347, z] for x in (-0.170, 0.170) for z in (-0.110, 0.110)])
_TISSUE_BASE = np.array([[x, -0.027675, z] for x in (-0.05483, 0.05483) for z in (-0.035855, 0.04674)])
# Resting convex colliders leave about 4 mm between the visible meshes.
_SUPPORT_TOLERANCE = 0.008


def measure_support(tray, tissue, threshold):
    """Compare support surfaces in unscaled tray space, including hidden layouts."""
    if not affine_pose(tray) or not affine_pose(tissue):
        raise ValueError("Invalid delivery geometry transform")
    relative = np.linalg.solve(tray, tissue)
    bottom = transformed(_TISSUE_BASE, relative)
    projection = coverage(_TRAY_FLOOR, bottom, up_axis=1, threshold=threshold)
    gap = float(bottom[:, 1].min() - _TRAY_FLOOR[0, 1])
    return {
        "pass": projection["pass"] and bool(relative[1, 1] > 0) and abs(gap) <= _SUPPORT_TOLERANCE,
        "gap_m": gap,
        "coverage": projection["coverage"],
    }


def bind_delivery_checks(group):
    """Snapshot both items together, never latch their initial tabletop poses."""
    from .chassis_at_target import ChassisAtTarget
    from .ontop import Ontop

    checks = [a.stage if isinstance(a, PolicyDispatchBudget) else a for a in group._actions]
    items = [
        a
        for a in checks
        if isinstance(a, Ontop)
        and a.passive_obj == "benchmark_delivery_plate_000"
        and a.active_obj in ("benchmark_tissue_000", "benchmark_tissue_000_01")
    ]
    if not items:
        return
    (chassis,) = (a for a in checks if isinstance(a, ChassisAtTarget))
    for item in items:
        item.delivery_snapshot = {}

    def on_arrival(action, event):
        if event != ActionEvent.FINISHED:
            return
        read = action.api_core.get_obj_world_transform_matrix
        tray = None
        for item in items:
            try:
                if tray is None:
                    tray = read(item._analyze_obj_name(item.passive_obj))
                tissue = read(item._analyze_obj_name(item.active_obj))
                result = measure_support(tray, tissue, item.threshold)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                result = {"pass": False, "error": str(exc)}
            item.delivery_snapshot.update(result, step=action.env.current_step)

    chassis.add_on_event(on_arrival)

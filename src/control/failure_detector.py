"""Failure detection predicates for pick-and-place manipulation."""

from enum import Enum
from typing import Optional, Tuple

import numpy as np


class FailureType(str, Enum):
    """Canonical failure modes logged per cycle."""

    NONE = "NONE"
    MISSED_GRASP = "MISSED_GRASP"
    DROPPED_MID_TRANSIT = "DROPPED_MID_TRANSIT"
    IK_OR_TIMEOUT = "IK_OR_TIMEOUT"


class CycleStatus(str, Enum):
    """Canonical cycle completion outcomes."""

    SUCCESS_FIRST_TRY = "SUCCESS_FIRST_TRY"
    SUCCESS_AFTER_RECOVERY = "SUCCESS_AFTER_RECOVERY"
    FAILED_AFTER_RETRIES = "FAILED_AFTER_RETRIES"


def check_grasp_success(
    ee_pos: np.ndarray,
    obj_pos: np.ndarray,
    jaw_gap_m: float,
    table_z: float = 0.75,
    cube_half_size: float = 0.022,
    min_jaw_gap_m: float = 0.022,
    min_lift_m: float = 0.035,
    max_ee_obj_dist_m: float = 0.075,
) -> Tuple[bool, FailureType, str]:
    """Verify grasp after closing gripper and lifting slightly.

    Returns:
        (is_ok, failure_type, reason)
    """
    if jaw_gap_m < min_jaw_gap_m:
        return (
            False,
            FailureType.MISSED_GRASP,
            f"Jaw closed empty (gap={jaw_gap_m:.4f}m < {min_jaw_gap_m:.4f}m)",
        )

    expected_min_z = table_z + cube_half_size + min_lift_m
    if float(obj_pos[2]) < expected_min_z:
        return (
            False,
            FailureType.MISSED_GRASP,
            f"Object stayed on table (z={obj_pos[2]:.4f}m < {expected_min_z:.4f}m)",
        )

    dist = float(np.linalg.norm(np.asarray(ee_pos) - np.asarray(obj_pos)))
    if dist > max_ee_obj_dist_m:
        return (
            False,
            FailureType.MISSED_GRASP,
            f"Object too far from EE after lift (dist={dist:.4f}m > {max_ee_obj_dist_m:.4f}m)",
        )

    return True, FailureType.NONE, "Grasp verified"


def check_transit_held(
    ee_pos: np.ndarray,
    obj_pos: np.ndarray,
    jaw_gap_m: float,
    table_z: float = 0.75,
    cube_half_size: float = 0.022,
    min_jaw_gap_m: float = 0.022,
    max_ee_obj_dist_m: float = 0.085,
    min_transit_clearance_m: float = 0.04,
) -> Tuple[bool, FailureType, str]:
    """Verify object remains securely held during transit to place zone."""
    dist = float(np.linalg.norm(np.asarray(ee_pos) - np.asarray(obj_pos)))
    if dist > max_ee_obj_dist_m:
        return (
            False,
            FailureType.DROPPED_MID_TRANSIT,
            f"Object diverged from EE mid-transit (dist={dist:.4f}m > {max_ee_obj_dist_m:.4f}m)",
        )

    if jaw_gap_m < min_jaw_gap_m:
        return (
            False,
            FailureType.DROPPED_MID_TRANSIT,
            f"Jaw closed empty mid-transit (gap={jaw_gap_m:.4f}m)",
        )

    expected_min_z = table_z + cube_half_size + min_transit_clearance_m
    if float(ee_pos[2]) > expected_min_z + 0.03 and float(obj_pos[2]) < expected_min_z:
        return (
            False,
            FailureType.DROPPED_MID_TRANSIT,
            f"Object dropped below transit height (z={obj_pos[2]:.4f}m < {expected_min_z:.4f}m)",
        )

    return True, FailureType.NONE, "Transit nominal"


def check_phase_timeout(elapsed_s: float, timeout_s: float, phase_name: str) -> Optional[Tuple[FailureType, str]]:
    """Return IK_OR_TIMEOUT if a phase exceeds its deadline."""
    if elapsed_s > timeout_s:
        return (
            FailureType.IK_OR_TIMEOUT,
            f"Phase {phase_name} timed out ({elapsed_s:.2f}s > {timeout_s:.2f}s)",
        )
    return None

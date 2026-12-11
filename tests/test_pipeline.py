"""Unit tests for IK solver, failure detectors, fault schedule, and cycle logger."""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from src.control.failure_detector import (
    FailureType,
    check_grasp_success,
    check_phase_timeout,
    check_transit_held,
)
from src.control.ik_solver import MuJoCoDLSIKSolver
from src.logging.cycle_logger import CycleLogger, CycleRecord
from src.sim.mujoco_env import DEFAULT_HOME_Q, FaultScheduleEntry, MuJoCoPickPlaceEnv, build_fault_schedule


class TestPickPlacePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = mujoco.MjModel.from_xml_path("assets/ur5e_pick_place.xml")
        cls.ik = MuJoCoDLSIKSolver(cls.model)

    def test_ik_reachable_and_unreachable(self) -> None:
        res_ok = self.ik.solve(np.array([0.45, -0.22, 0.78]), DEFAULT_HOME_Q)
        self.assertTrue(res_ok.success)
        self.assertLess(res_ok.pos_error, 0.005)

        res_bad = self.ik.solve(np.array([2.5, 2.5, 1.5]), DEFAULT_HOME_Q)
        self.assertFalse(res_bad.success)

    def test_ik_recovery_seeds_and_tilt(self) -> None:
        # Near-boundary pose fails straight-down IK from DEFAULT_HOME_Q
        boundary_hover = np.array([0.76, -0.36, 0.912])
        res_nom = self.ik.solve(boundary_hover, DEFAULT_HOME_Q)
        self.assertFalse(res_nom.success)

        # Multi-seed + tilted approach recovers
        res_rec = self.ik.solve_with_recovery(boundary_hover, DEFAULT_HOME_Q, tilt_angles_rad=(0.0, 0.38, 0.61))
        self.assertTrue(res_rec.success)
        self.assertLess(res_rec.pos_error, 0.01)

        # Truly out-of-workspace pose still fails cleanly
        res_unreach = self.ik.solve_with_recovery(np.array([1.10, -0.52, 0.782]), DEFAULT_HOME_Q)
        self.assertFalse(res_unreach.success)

    def test_dropped_midway_no_sim_reset(self) -> None:
        env = MuJoCoPickPlaceEnv("assets/ur5e_pick_place.xml")
        try:
            env.reset_cycle(seed=1, fault_entry=FaultScheduleEntry(FailureType.DROPPED_MID_TRANSIT))
            # Move cube to a fallen mid-table position and notify retry
            fallen_pos = np.array([0.50, 0.02, 0.772])
            env.data.qpos[env.cube_qpos_adr : env.cube_qpos_adr + 3] = fallen_pos
            env.notify_retry_attempt(1)
            obs_pos, _ = env.get_object_pose()
            np.testing.assert_allclose(obs_pos, fallen_pos, atol=1e-6)
        finally:
            env.close()

    def test_failure_detectors(self) -> None:
        ee = np.array([0.45, -0.22, 0.85])
        obj_held = np.array([0.45, -0.22, 0.85])
        ok, ftype, _ = check_grasp_success(ee, obj_held, jaw_gap_m=0.044, table_z=0.75)
        self.assertTrue(ok)
        self.assertEqual(ftype, FailureType.NONE)

        # Empty jaw
        ok, ftype, _ = check_grasp_success(ee, obj_held, jaw_gap_m=0.005, table_z=0.75)
        self.assertFalse(ok)
        self.assertEqual(ftype, FailureType.MISSED_GRASP)

        # Dropped mid-transit
        obj_dropped = np.array([0.45, 0.0, 0.772])
        ok, ftype, _ = check_transit_held(ee, obj_dropped, jaw_gap_m=0.044, table_z=0.75)
        self.assertFalse(ok)
        self.assertEqual(ftype, FailureType.DROPPED_MID_TRANSIT)
        
    def test_fault_schedule_deterministic(self) -> None:
        s1 = build_fault_schedule(50, seed=42)
        s2 = build_fault_schedule(50, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 50)

    def test_cycle_logger_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = CycleLogger(output_dir=tmpdir, run_name="unit")
            logger.log(
                CycleRecord(
                    cycle_id=1,
                    status="SUCCESS_FIRST_TRY",
                    failure_type="NONE",
                    recovery_attempts=0,
                    recovery_duration_s=0.0,
                    total_cycle_time_s=4.0,
                    placed_verified=True,
                    timestamp=CycleRecord.now_iso(),
                )
            )
            logger.log(
                CycleRecord(
                    cycle_id=2,
                    status="SUCCESS_AFTER_RECOVERY",
                    failure_type="MISSED_GRASP",
                    recovery_attempts=1,
                    recovery_duration_s=3.5,
                    total_cycle_time_s=8.0,
                    placed_verified=True,
                    timestamp=CycleRecord.now_iso(),
                )
            )
            summary = logger.summarize()
            self.assertEqual(summary["total_cycles"], 2)
            self.assertEqual(summary["success_rate_pct"], 100.0)
            self.assertEqual(summary["recovery_events"], 1)
            self.assertTrue((Path(tmpdir) / "unit_cycles.csv").exists())
            self.assertTrue((Path(tmpdir) / "unit_cycles.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
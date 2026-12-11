"""MuJoCo simulation environment for 6-DOF UR5e pick-and-place with fault injection."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from src.control.failure_detector import FailureType

DEFAULT_HOME_Q = np.array([0.0, 0.25, 1.35, 1.5416, 0.0, 0.0], dtype=np.float64)
PICK_ZONE_CENTER = np.array([0.45, -0.22, 0.772], dtype=np.float64)
PLACE_ZONE_CENTER = np.array([0.45, 0.22, 0.772], dtype=np.float64)
TABLE_TOP_Z = 0.75


@dataclass
class FaultScheduleEntry:
    """Deterministic fault injection configuration for a single cycle."""

    fault_type: FailureType
    persistent: bool = False  # If True, persists across retries to test retry cap


def build_fault_schedule(num_cycles: int, seed: int = 42) -> Dict[int, FaultScheduleEntry]:
    """Generate a reproducible fault schedule across `num_cycles` cycles.

    Roughly:
      - ~68% nominal
      - ~14% recoverable MISSED_GRASP
      - ~10% recoverable DROPPED_MID_TRANSIT
      - ~4%  recoverable IK_OR_TIMEOUT (near-boundary/singular pose, solved via safe pose + alt seed/tilt)
      - ~4%  persistent IK_OR_TIMEOUT (unreachable pose, tests retry cap & clean abort)
    """
    rng = np.random.default_rng(seed)
    schedule: Dict[int, FaultScheduleEntry] = {}

    for cid in range(1, num_cycles + 1):
        r = float(rng.random())
        if r < 0.68:
            schedule[cid] = FaultScheduleEntry(FailureType.NONE, persistent=False)
        elif r < 0.82:
            schedule[cid] = FaultScheduleEntry(FailureType.MISSED_GRASP, persistent=False)
        elif r < 0.92:
            schedule[cid] = FaultScheduleEntry(FailureType.DROPPED_MID_TRANSIT, persistent=False)
        elif r < 0.96:
            schedule[cid] = FaultScheduleEntry(FailureType.IK_OR_TIMEOUT, persistent=False)
        else:
            schedule[cid] = FaultScheduleEntry(FailureType.IK_OR_TIMEOUT, persistent=True)

    return schedule


class MuJoCoPickPlaceEnv:
    """Headless or GUI-enabled MuJoCo environment for UR5e pick-and-place."""

    def __init__(
        self,
        xml_path: str = "assets/ur5e_pick_place.xml",
        gui: bool = False,
        record_frames: bool = False,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
        self.cube_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
        self.cube_qpos_adr = int(self.model.jnt_qposadr[self.cube_jnt_id])
        self.cube_qvel_adr = int(self.model.jnt_dofadr[self.cube_jnt_id])

        self.arm_cmd = DEFAULT_HOME_Q.copy()
        self.gripper_cmd = 0.042

        self.gui = gui
        self._viewer = None
        if self.gui:
            from mujoco import viewer as mj_viewer

            self._viewer = mj_viewer.launch_passive(self.model, self.data)

        self.record_frames = record_frames
        self._renderer: Optional[mujoco.Renderer] = None
        if self.record_frames:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)

        # Active fault state for the current cycle
        self.active_fault = FailureType.NONE
        self.fault_persistent = False
        self._fault_triggered_this_attempt = False
        self._drop_release_timer = 0.0
        self._attempt_index = 0

        self.reset_cycle(seed=0, fault_entry=FaultScheduleEntry(FailureType.NONE))

    def reset_cycle(
        self,
        seed: int = 0,
        fault_entry: Optional[FaultScheduleEntry] = None,
    ) -> None:
        """Reset robot to home pose and spawn cube in pick zone with small random jitter."""
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:6] = DEFAULT_HOME_Q
        self.data.qpos[6:8] = [0.042, 0.042]
        self.arm_cmd = DEFAULT_HOME_Q.copy()
        self.gripper_cmd = 0.042

        # Spawn cube in pick zone with +/- 2.5 cm XY jitter, or edge/out-of-reach for IK_OR_TIMEOUT
        if fault_entry is not None and fault_entry.fault_type == FailureType.IK_OR_TIMEOUT:
            if fault_entry.persistent:
                # Truly out of workspace: even multi-seed + tilted approach cannot reach
                cube_pos = np.array([1.10, -0.52, TABLE_TOP_Z + 0.022], dtype=np.float64)
            else:
                # Near-boundary corner: straight-down IK from home fails, tilted + alt-seed succeeds
                cube_pos = np.array([0.76, -0.36, TABLE_TOP_Z + 0.022], dtype=np.float64)
        else:
            jitter = rng.uniform(-0.025, 0.025, size=2)
            cube_pos = PICK_ZONE_CENTER.copy()
            cube_pos[0] += jitter[0]
            cube_pos[1] += jitter[1]

        self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = cube_pos
        self.data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0

        self.data.ctrl[:6] = self.arm_cmd
        self.data.ctrl[6] = self.gripper_cmd

        mujoco.mj_forward(self.model, self.data)

        if fault_entry is None:
            fault_entry = FaultScheduleEntry(FailureType.NONE)
        self.active_fault = fault_entry.fault_type
        self.fault_persistent = fault_entry.persistent
        self._fault_triggered_this_attempt = False
        self._drop_release_timer = 0.0
        self._attempt_index = 0

        # Let cube settle briefly
        self.step(25)

    def notify_retry_attempt(self, attempt_index: int) -> None:
        """Called when controller begins a recovery retry attempt."""
        self._attempt_index = attempt_index
        self._fault_triggered_this_attempt = False
        self._drop_release_timer = 0.0

    def set_arm_targets(self, q_target: np.ndarray) -> None:
        self.arm_cmd = np.asarray(q_target, dtype=np.float64).copy()

    def set_gripper_target(self, width: float) -> None:
        self.gripper_cmd = float(np.clip(width, 0.0, 0.045))

    def _apply_fault_injection(self, dt: float) -> None:
        """Inject controlled physical faults when scheduled for the current attempt."""
        if self.active_fault == FailureType.NONE:
            return
        # Non-persistent faults only trigger on attempt 0
        if not self.fault_persistent and self._attempt_index > 0:
            return

        ee_pos = self.get_ee_pose()[0]
        obj_pos = self.get_object_pose()[0]

        if self.active_fault == FailureType.MISSED_GRASP and not self._fault_triggered_this_attempt:
            # When EE descends close to the cube, nudge the cube sideways by 6 cm
            if float(ee_pos[2]) < TABLE_TOP_Z + 0.08 and float(np.linalg.norm(ee_pos[:2] - obj_pos[:2])) < 0.06:
                self.data.qpos[self.cube_qpos_adr + 1] += 0.06
                self.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 6] = 0.0
                mujoco.mj_forward(self.model, self.data)
                self._fault_triggered_this_attempt = True

        elif self.active_fault == FailureType.DROPPED_MID_TRANSIT:
            # Once lifted above transit height and moving toward place zone (y > -0.05), slip grip briefly
            if not self._fault_triggered_this_attempt:
                if float(obj_pos[2]) > TABLE_TOP_Z + 0.11 and float(ee_pos[1]) > -0.05:
                    self._fault_triggered_this_attempt = True
                    self._drop_release_timer = 0.20

            if self._drop_release_timer > 0.0:
                self._drop_release_timer -= dt
                self.data.ctrl[6] = 0.042  # momentary grip release

    def step(self, n_steps: int = 5) -> None:
        """Advance physics by `n_steps` MuJoCo timesteps."""
        dt = float(self.model.opt.timestep)
        for _ in range(n_steps):
            self.data.ctrl[:6] = self.arm_cmd
            self.data.ctrl[6] = self.gripper_cmd
            self._apply_fault_injection(dt)
            mujoco.mj_step(self.model, self.data)

        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[:6].copy()

    def get_joint_velocities(self) -> np.ndarray:
        return self.data.qvel[:6].copy()

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ee_pos[3], ee_quat_wxyz[4])."""
        pos = self.data.site_xpos[self.ee_site_id].copy()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.ee_site_id])
        return pos, quat

    def get_object_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (obj_pos[3], obj_quat_wxyz[4])."""
        pos = self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3].copy()
        quat = self.data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7].copy()
        return pos, quat

    def get_jaw_gap(self) -> float:
        """Return physical gap between finger inner faces in meters."""
        left_slide = float(self.data.qpos[6])
        right_slide = float(self.data.qpos[7])
        return 0.004 + left_slide + right_slide

    def is_object_in_place_zone(self, tol_xy: float = 0.09) -> bool:
        obj_pos, _ = self.get_object_pose()
        dist_xy = float(np.linalg.norm(obj_pos[:2] - PLACE_ZONE_CENTER[:2]))
        on_table = abs(float(obj_pos[2]) - (TABLE_TOP_Z + 0.022)) < 0.025
        return dist_xy <= tol_xy and on_table

    def render_frame(self, camera_name: str = "cam_overview") -> Optional[np.ndarray]:
        if self._renderer is None:
            return None
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render()

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

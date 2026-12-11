"""ROS 2 pick-and-place state machine node with failure detection and bounded recovery."""

from enum import Enum
from typing import Optional

import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, Int32

from src.control.failure_detector import (
    CycleStatus,
    FailureType,
    check_grasp_success,
    check_phase_timeout,
    check_transit_held,
)
from src.control.ik_solver import MuJoCoDLSIKSolver
from src.logging.cycle_logger import CycleRecord
from src.sim.mujoco_env import DEFAULT_HOME_Q, PLACE_ZONE_CENTER, TABLE_TOP_Z

RECOVERY_READY_Q = np.array([-0.35, 0.35, 1.15, 1.45, 0.0, 0.0], dtype=np.float64)


class ArmState(str, Enum):
    """Explicit pick-and-place + recovery state machine."""

    IDLE = "IDLE"
    APPROACH_PICK = "APPROACH_PICK"
    DESCEND_PICK = "DESCEND_PICK"
    CLOSE_GRIP = "CLOSE_GRIP"
    LIFT_VERIFY = "LIFT_VERIFY"
    VERIFY_GRASP = "VERIFY_GRASP"
    LIFT_TRANSIT = "LIFT_TRANSIT"
    APPROACH_PLACE = "APPROACH_PLACE"
    RELEASE = "RELEASE"
    RETURN_SAFE = "RETURN_SAFE"
    RETRACT_SAFE = "RETRACT_SAFE"
    RETRY_OR_SKIP = "RETRY_OR_SKIP"
    DONE = "DONE"


class PickPlaceRecoveryNode(Node):
    """ROS 2 controller node executing pick-and-place with bounded failure recovery."""

    def __init__(
        self,
        ik_solver: MuJoCoDLSIKSolver,
        recovery_enabled: bool = True,
        max_retries: int = 2,
        dt: float = 0.02,
    ) -> None:
        super().__init__("pick_place_recovery_node")
        self.ik = ik_solver
        self.recovery_enabled = recovery_enabled
        self.max_retries = max_retries
        self.dt = dt

        # ROS 2 pub/sub
        self.arm_cmd_pub = self.create_publisher(Float64MultiArray, "/arm_joint_cmd", 10)
        self.gripper_cmd_pub = self.create_publisher(Float64, "/gripper_cmd", 10)
        self.retry_pub = self.create_publisher(Int32, "/sim/retry_notify", 10)

        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
        self.create_subscription(PoseStamped, "/ee_pose", self._on_ee_pose, 10)
        self.create_subscription(PoseStamped, "/object_pose", self._on_object_pose, 10)
        self.create_subscription(Float64MultiArray, "/gripper_state", self._on_gripper_state, 10)

        # Latest sensor observations
        self.q_curr = DEFAULT_HOME_Q.copy()
        self.q_cmd_smooth = DEFAULT_HOME_Q.copy()
        self.ee_pos = np.zeros(3, dtype=np.float64)
        self.obj_pos = np.zeros(3, dtype=np.float64)
        self.jaw_gap_m = 0.088
        self.in_place_zone = False
        self._has_joint_obs = False
        self._has_ee_obs = False
        self._has_obj_obs = False
        self._has_grip_obs = False

        # Cycle state
        self.cycle_id = 0
        self.state = ArmState.IDLE
        self.sim_time_s = 0.0
        self.state_enter_s = 0.0
        self.q_goal = DEFAULT_HOME_Q.copy()
        self.grip_goal = 0.042

        self.retries = 0
        self.first_failure_type = FailureType.NONE
        self.last_failure_type = FailureType.NONE
        self.last_failure_reason = ""
        self.recovery_start_s: Optional[float] = None
        self.recovery_duration_s = 0.0
        self.target_pick_pos = np.zeros(3, dtype=np.float64)
        self.approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.last_ik_seed = "current"
        self.retract_goal_q = DEFAULT_HOME_Q.copy()
        self._prev_obj_pos = np.zeros(3, dtype=np.float64)

    def _on_joint_states(self, msg: JointState) -> None:
        if len(msg.position) >= 6:
            self.q_curr = np.array(msg.position[:6], dtype=np.float64)
            self._has_joint_obs = True

    def _on_ee_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.ee_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self._has_ee_obs = True

    def _on_object_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.obj_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self._has_obj_obs = True

    def _on_gripper_state(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2:
            self.jaw_gap_m = float(msg.data[0])
            self.in_place_zone = bool(msg.data[1] > 0.5)
            self._has_grip_obs = True

    def is_ready(self) -> bool:
        return self._has_joint_obs and self._has_ee_obs and self._has_obj_obs and self._has_grip_obs

    def start_cycle(self, cycle_id: int) -> None:
        """Initialize state machine for a new pick-and-place cycle."""
        self.cycle_id = cycle_id
        self.state = ArmState.IDLE
        self.sim_time_s = 0.0
        self.state_enter_s = 0.0
        self.q_goal = DEFAULT_HOME_Q.copy()
        self.q_cmd_smooth = DEFAULT_HOME_Q.copy()
        self.grip_goal = 0.042
        self.retries = 0
        self.first_failure_type = FailureType.NONE
        self.last_failure_type = FailureType.NONE
        self.last_failure_reason = ""
        self.recovery_start_s = None
        self.recovery_duration_s = 0.0
        self.approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.last_ik_seed = "current"
        self.retract_goal_q = DEFAULT_HOME_Q.copy()
        self._prev_obj_pos = np.zeros(3, dtype=np.float64)
        self._has_joint_obs = False
        self._has_ee_obs = False
        self._has_obj_obs = False
        self._has_grip_obs = False

    def _transition(self, new_state: ArmState) -> None:
        self.state = new_state
        self.state_enter_s = self.sim_time_s

    def _trigger_failure(self, ftype: FailureType, reason: str) -> None:
        if self.first_failure_type == FailureType.NONE:
            self.first_failure_type = ftype
        self.last_failure_type = ftype
        self.last_failure_reason = reason
        if self.recovery_start_s is None:
            self.recovery_start_s = self.sim_time_s
        self._prev_obj_pos = self.obj_pos.copy()

        # Choose a safe retraction pose; if already at home on IK failure, move to RECOVERY_READY_Q
        if ftype == FailureType.IK_OR_TIMEOUT and float(np.linalg.norm(self.q_curr - DEFAULT_HOME_Q)) < 0.12:
            self.retract_goal_q = RECOVERY_READY_Q.copy()
        else:
            self.retract_goal_q = DEFAULT_HOME_Q.copy()

        self.get_logger().warn(f"[Cycle {self.cycle_id}] {ftype.value}: {reason}")
        self._transition(ArmState.RETRACT_SAFE)

    def _plan_ee(self, target_pos: np.ndarray, allow_recovery_ik: bool = False) -> bool:
        res = self.ik.solve(target_pos, self.q_curr, target_z_axis=self.approach_axis)
        if not res.success and (allow_recovery_ik or self.retries > 0):
            res = self.ik.solve_with_recovery(target_pos, self.q_curr, tilt_angles_rad=(0.0, 0.38, 0.61))
            if res.success and res.approach_axis is not None:
                self.approach_axis = res.approach_axis.copy()
                self.last_ik_seed = res.seed_name
        if not res.success:
            self._trigger_failure(
                FailureType.IK_OR_TIMEOUT,
                f"IK failed for {np.round(target_pos, 3).tolist()} (pos_err={res.pos_error:.3f}m)",
            )
            return False
        self.q_goal = res.q_target
        return True

    def _at_goal(self, tol_rad: float = 0.035) -> bool:
        return bool(np.linalg.norm(self.q_curr - self.q_goal) < tol_rad)

    def _publish_commands(self) -> None:
        # Smoothly rate-limit joint commands to prevent inertial object slip
        diff = self.q_goal - self.q_cmd_smooth
        max_step = 0.040  # rad per 20ms tick (~2.0 rad/s)
        norm = float(np.linalg.norm(diff))
        if norm > max_step:
            self.q_cmd_smooth = self.q_cmd_smooth + diff * (max_step / norm)
        else:
            self.q_cmd_smooth = self.q_goal.copy()

        arm_msg = Float64MultiArray()
        arm_msg.data = self.q_cmd_smooth.tolist()
        self.arm_cmd_pub.publish(arm_msg)

        grip_msg = Float64()
        grip_msg.data = float(self.grip_goal)
        self.gripper_cmd_pub.publish(grip_msg)

    def step(self) -> Optional[CycleRecord]:
        """Advance state machine by one control tick (`self.dt`). Returns CycleRecord when DONE."""
        if not self.is_ready():
            return None

        self.sim_time_s += self.dt
        elapsed = self.sim_time_s - self.state_enter_s

        # Global per-phase timeout guard (prevents any deadlock)
        if self.state not in (ArmState.IDLE, ArmState.DONE, ArmState.VERIFY_GRASP, ArmState.RETRY_OR_SKIP):
            timeout_res = check_phase_timeout(elapsed, timeout_s=3.5, phase_name=self.state.value)
            if timeout_res is not None:
                self._trigger_failure(timeout_res[0], timeout_res[1])

        if self.state == ArmState.IDLE:
            self.grip_goal = 0.042
            self.target_pick_pos = self.obj_pos.copy()
            hover_pick = self.target_pick_pos + np.array([0.0, 0.0, 0.14])
            if self._plan_ee(hover_pick):
                self._transition(ArmState.APPROACH_PICK)

        elif self.state == ArmState.APPROACH_PICK:
            if self._at_goal(tol_rad=0.065):
                # Refresh live object pose in case a dropped block settled further
                self.target_pick_pos = self.obj_pos.copy()
                grasp_pose = self.target_pick_pos + np.array([0.0, 0.0, 0.010])
                if self._plan_ee(grasp_pose):
                    self._transition(ArmState.DESCEND_PICK)

        elif self.state == ArmState.DESCEND_PICK:
            if self._at_goal(tol_rad=0.03) or elapsed > 1.5:
                self.grip_goal = 0.0
                self._transition(ArmState.CLOSE_GRIP)

        elif self.state == ArmState.CLOSE_GRIP:
            if elapsed >= 0.45:
                lift_pos = self.target_pick_pos + np.array([0.0, 0.0, 0.085])
                if self._plan_ee(lift_pos):
                    self._transition(ArmState.LIFT_VERIFY)

        elif self.state == ArmState.LIFT_VERIFY:
            if self._at_goal(tol_rad=0.04) or elapsed >= 0.65:
                self._transition(ArmState.VERIFY_GRASP)

        elif self.state == ArmState.VERIFY_GRASP:
            ok, ftype, reason = check_grasp_success(
                self.ee_pos, self.obj_pos, self.jaw_gap_m, table_z=TABLE_TOP_Z
            )
            if not ok:
                self._trigger_failure(ftype, reason)
            else:
                self.approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                place_hover = PLACE_ZONE_CENTER + np.array([0.0, 0.0, 0.17])
                if self._plan_ee(place_hover):
                    self._transition(ArmState.LIFT_TRANSIT)

        elif self.state == ArmState.LIFT_TRANSIT:
            ok, ftype, reason = check_transit_held(
                self.ee_pos, self.obj_pos, self.jaw_gap_m, table_z=TABLE_TOP_Z
            )
            if not ok:
                self._trigger_failure(ftype, reason)
            elif self._at_goal(tol_rad=0.04):
                place_pose = PLACE_ZONE_CENTER + np.array([0.0, 0.0, 0.025])
                if self._plan_ee(place_pose):
                    self._transition(ArmState.APPROACH_PLACE)

        elif self.state == ArmState.APPROACH_PLACE:
            ok, ftype, reason = check_transit_held(
                self.ee_pos, self.obj_pos, self.jaw_gap_m, table_z=TABLE_TOP_Z
            )
            if not ok:
                self._trigger_failure(ftype, reason)
            elif self._at_goal(tol_rad=0.04) or elapsed > 0.9:
                self.grip_goal = 0.042
                self._transition(ArmState.RELEASE)

        elif self.state == ArmState.RELEASE:
            if elapsed >= 0.30:
                self.q_goal = DEFAULT_HOME_Q.copy()
                self._transition(ArmState.RETURN_SAFE)

        elif self.state == ArmState.RETURN_SAFE:
            if self._at_goal(tol_rad=0.06) or elapsed > 1.0:
                if self.recovery_start_s is not None:
                    self.recovery_duration_s = self.sim_time_s - self.recovery_start_s
                self._transition(ArmState.DONE)
                return self._build_record(succeeded=True)

        elif self.state == ArmState.RETRACT_SAFE:
            # Always open gripper and retract to collision-free safe pose
            self.grip_goal = 0.042
            self.q_goal = self.retract_goal_q.copy()
            obj_settled = float(np.linalg.norm(self.obj_pos - self._prev_obj_pos)) < 0.002
            self._prev_obj_pos = self.obj_pos.copy()
            min_retract_s = 0.70 if self.last_failure_type == FailureType.DROPPED_MID_TRANSIT else 0.40
            if (self._at_goal(tol_rad=0.06) and elapsed >= min_retract_s and (obj_settled or elapsed >= 1.1)) or elapsed >= 1.2:
                self._transition(ArmState.RETRY_OR_SKIP)

        elif self.state == ArmState.RETRY_OR_SKIP:
            if self.recovery_enabled and self.retries < self.max_retries:
                self.retries += 1
                msg = Int32()
                msg.data = self.retries
                self.retry_pub.publish(msg)

                # Re-query live object pose (e.g. where a dropped block landed) without sim reset
                self.target_pick_pos = self.obj_pos.copy()
                hover_z = 0.12 if self.retries == 1 else 0.10
                hover_pick = self.target_pick_pos + np.array([0.0, 0.0, hover_z])
                tilts = (0.0, 0.38) if self.retries == 1 else (0.38, 0.61)

                res = self.ik.solve_with_recovery(hover_pick, self.q_curr, tilt_angles_rad=tilts)
                if res.success:
                    if res.approach_axis is not None:
                        self.approach_axis = res.approach_axis.copy()
                    self.last_ik_seed = res.seed_name
                    self.q_goal = res.q_target
                    self.get_logger().info(
                        f"[Cycle {self.cycle_id}] Recovery retry {self.retries}/{self.max_retries} "
                        f"at {np.round(self.target_pick_pos, 3).tolist()} via {self.last_ik_seed}"
                    )
                    self._transition(ArmState.APPROACH_PICK)
                else:
                    self._trigger_failure(
                        FailureType.IK_OR_TIMEOUT,
                        f"Recovery IK failed for {np.round(hover_pick, 3).tolist()} (pos_err={res.pos_error:.3f}m)",
                    )
            else:
                if self.recovery_start_s is not None:
                    self.recovery_duration_s = self.sim_time_s - self.recovery_start_s
                self._transition(ArmState.DONE)
                return self._build_record(succeeded=False)

        self._publish_commands()
        return None

    def _build_record(self, succeeded: bool) -> CycleRecord:
        if not succeeded:
            status = CycleStatus.FAILED_AFTER_RETRIES.value
        elif self.retries > 0:
            status = CycleStatus.SUCCESS_AFTER_RECOVERY.value
        else:
            status = CycleStatus.SUCCESS_FIRST_TRY.value

        notes = self.last_failure_reason if self.first_failure_type != FailureType.NONE else "Nominal cycle"
        return CycleRecord(
            cycle_id=self.cycle_id,
            status=status,
            failure_type=self.first_failure_type.value,
            recovery_attempts=self.retries,
            recovery_duration_s=round(self.recovery_duration_s, 3),
            total_cycle_time_s=round(self.sim_time_s, 3),
            placed_verified=bool(succeeded and self.in_place_zone),
            timestamp=CycleRecord.now_iso(),
            notes=notes,
        )

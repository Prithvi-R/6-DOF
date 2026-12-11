"""ROS 2 node wrapping the MuJoCo pick-and-place simulation."""

from typing import Optional

import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, Int32
from std_srvs.srv import Trigger

from src.sim.mujoco_env import FaultScheduleEntry, MuJoCoPickPlaceEnv

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]


def _make_pose_msg(pos: np.ndarray, quat_wxyz: np.ndarray, stamp, frame_id: str = "world") -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(pos[0])
    msg.pose.position.y = float(pos[1])
    msg.pose.position.z = float(pos[2])
    msg.pose.orientation.w = float(quat_wxyz[0])
    msg.pose.orientation.x = float(quat_wxyz[1])
    msg.pose.orientation.y = float(quat_wxyz[2])
    msg.pose.orientation.z = float(quat_wxyz[3])
    return msg


class MuJoCoSimNode(Node):
    """ROS 2 bridge for MuJoCoPickPlaceEnv."""

    def __init__(self, env: MuJoCoPickPlaceEnv) -> None:
        super().__init__("mujoco_sim_node")
        self.env = env
        self._pending_seed = 0
        self._pending_fault: Optional[FaultScheduleEntry] = None

        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.ee_pub = self.create_publisher(PoseStamped, "/ee_pose", 10)
        self.obj_pub = self.create_publisher(PoseStamped, "/object_pose", 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, "/gripper_state", 10)

        self.create_subscription(Float64MultiArray, "/arm_joint_cmd", self._on_arm_cmd, 10)
        self.create_subscription(Float64, "/gripper_cmd", self._on_gripper_cmd, 10)
        self.create_subscription(Int32, "/sim/retry_notify", self._on_retry_notify, 10)

        self.create_service(Trigger, "/sim/reset_cycle", self._on_reset_srv)

    def _on_arm_cmd(self, msg: Float64MultiArray) -> None:
        if len(msg.data) == 6:
            self.env.set_arm_targets(np.array(msg.data, dtype=np.float64))

    def _on_gripper_cmd(self, msg: Float64) -> None:
        self.env.set_gripper_target(float(msg.data))

    def _on_retry_notify(self, msg: Int32) -> None:
        self.env.notify_retry_attempt(int(msg.data))

    def _on_reset_srv(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        self.env.reset_cycle(seed=self._pending_seed, fault_entry=self._pending_fault)
        self.publish_state()
        res.success = True
        res.message = f"Reset cycle seed={self._pending_seed}"
        return res

    def prepare_next_cycle(self, seed: int, fault_entry: Optional[FaultScheduleEntry]) -> None:
        self._pending_seed = seed
        self._pending_fault = fault_entry
        self.env.reset_cycle(seed=seed, fault_entry=fault_entry)
        self.publish_state()

    def step_and_publish(self, physics_substeps: int = 10) -> None:
        """Advance physics by `physics_substeps` (10 * 2ms = 20ms = 50 Hz) and publish ROS 2 state."""
        self.env.step(physics_substeps)
        self.publish_state()

    def publish_state(self) -> None:
        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.name = JOINT_NAMES
        js.position = self.env.get_joint_positions().tolist()
        js.velocity = self.env.get_joint_velocities().tolist()
        self.joint_pub.publish(js)

        ee_pos, ee_quat = self.env.get_ee_pose()
        self.ee_pub.publish(_make_pose_msg(ee_pos, ee_quat, stamp))

        obj_pos, obj_quat = self.env.get_object_pose()
        self.obj_pub.publish(_make_pose_msg(obj_pos, obj_quat, stamp))

        g_msg = Float64MultiArray()
        g_msg.data = [
            float(self.env.get_jaw_gap()),
            1.0 if self.env.is_object_in_place_zone() else 0.0,
        ]
        self.gripper_pub.publish(g_msg)

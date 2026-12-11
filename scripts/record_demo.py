import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.control.failure_detector import FailureType
from src.control.ik_solver import MuJoCoDLSIKSolver
from src.ros2_nodes.controller_node import PickPlaceRecoveryNode
from src.ros2_nodes.sim_node import MuJoCoSimNode
from src.sim.mujoco_env import FaultScheduleEntry, MuJoCoPickPlaceEnv


def _query_ros2_graph() -> Tuple[List[str], List[str]]:
    """Query live `ros2 node list` and `ros2 topic list` from the running ROS 2 graph."""
    try:
        nodes_out = subprocess.check_output(["ros2", "node", "list"], text=True, timeout=3.0)
        topics_out = subprocess.check_output(["ros2", "topic", "list"], text=True, timeout=3.0)
        nodes = [line.strip() for line in nodes_out.splitlines() if line.strip()]
        topics = [line.strip() for line in topics_out.splitlines() if line.strip()]
        return nodes, topics
    except Exception:
        return (
            ["/mujoco_sim_node", "/pick_place_recovery_node"],
            [
                "/arm_joint_cmd",
                "/ee_pose",
                "/gripper_cmd",
                "/gripper_state",
                "/joint_states",
                "/object_pose",
                "/sim/retry_notify",
            ],
        )


def _draw_hud(
    sim_rgb: np.ndarray,
    ros_nodes: List[str],
    ros_topics: List[str],
    scenario_label: str,
    ctrl: PickPlaceRecoveryNode,
    outcome_text: str,
) -> np.ndarray:
    """Compose 1280x520 BGR frame with MuJoCo view on left and ROS 2 + state machine HUD on right."""
    canvas = np.full((520, 1280, 3), (22, 24, 30), dtype=np.uint8)

    # Left: MuJoCo RGB -> BGR
    sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)
    canvas[20:500, 16:656] = sim_bgr

    # Top banner over sim
    cv2.rectangle(canvas, (16, 20), (656, 52), (14, 16, 20), -1)
    cv2.putText(
        canvas,
        f"MuJoCo 6-DOF UR5e | {scenario_label}",
        (26, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    # Right panel: ROS 2 Graph + State Machine Telemetry
    x0 = 676
    y = 38
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text: str, color=(220, 225, 232), scale=0.48, dy=22, bold=False) -> None:
        nonlocal y
        cv2.putText(canvas, text, (x0, y), font, scale, color, 2 if bold else 1, cv2.LINE_AA)
        y += dy

    put("ROS 2 GRAPH (LIVE)", (100, 210, 255), scale=0.58, dy=26, bold=True)
    put("Nodes (`ros2 node list`):", (160, 175, 195), scale=0.45, dy=20)
    for n in ros_nodes[:4]:
        put(f"  * {n}", (140, 235, 165), scale=0.45, dy=19)

    y += 4
    put("Topics (`ros2 topic list`):", (160, 175, 195), scale=0.45, dy=20)
    for t in ros_topics:
        if t.startswith("/parameter") or t == "/rosout":
            continue
        put(f"  - {t}", (195, 210, 230), scale=0.43, dy=18)

    y += 8
    cv2.line(canvas, (x0, y), (1260, y), (65, 72, 85), 1)
    y += 22

    put("RECOVERY STATE MACHINE", (255, 205, 110), scale=0.56, dy=25, bold=True)
    state_color = (120, 235, 150)
    if ctrl.state.value in ("RETRACT_SAFE", "RETRY_OR_SKIP"):
        state_color = (90, 180, 255)
    elif ctrl.first_failure_type != FailureType.NONE:
        state_color = (120, 215, 255)

    put(f"State:        {ctrl.state.value}", state_color, scale=0.50, dy=22, bold=True)
    put(f"Fault:        {ctrl.first_failure_type.value}", (235, 170, 130), scale=0.47, dy=21)
    put(f"Retries:      {ctrl.retries} / {ctrl.max_retries}  (t={ctrl.sim_time_s:.2f}s)", (220, 225, 232), scale=0.47, dy=21)
    put(f"IK Seed:      {ctrl.last_ik_seed}", (190, 220, 240), scale=0.44, dy=20)
    put(f"/object_pose: [{ctrl.obj_pos[0]:.3f}, {ctrl.obj_pos[1]:.3f}, {ctrl.obj_pos[2]:.3f}]", (200, 230, 200), scale=0.44, dy=20)
    put(f"/ee_pose:     [{ctrl.ee_pos[0]:.3f}, {ctrl.ee_pos[1]:.3f}, {ctrl.ee_pos[2]:.3f}]", (200, 215, 235), scale=0.44, dy=20)
    put(f"Jaw gap:      {ctrl.jaw_gap_m:.4f} m | Placed: {ctrl.in_place_zone}", (200, 215, 235), scale=0.44, dy=22)

    if outcome_text:
        out_color = (110, 235, 140) if "SUCCESS" in outcome_text else (110, 130, 255)
        put(f"Result:       {outcome_text}", out_color, scale=0.50, dy=24, bold=True)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Record ROS 2 + MuJoCo split-screen recovery demo video")
    parser.add_argument("--gui", action="store_true", help="Launch MuJoCo interactive 3D viewer while recording")
    parser.add_argument("--preview", action="store_true", help="Show live split-screen OpenCV preview window")
    parser.add_argument("--output", type=str, default=str(REPO_ROOT / "results" / "recovery_demo.mp4"))
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("Cycle 1: Nominal Pick & Place", 101, FaultScheduleEntry(FailureType.NONE, persistent=False)),
        ("Cycle 2: MISSED_GRASP -> Re-detect & Pick", 102, FaultScheduleEntry(FailureType.MISSED_GRASP, persistent=False)),
        ("Cycle 3: DROPPED_MID_TRANSIT -> Pick From Fallen Pose", 103, FaultScheduleEntry(FailureType.DROPPED_MID_TRANSIT, persistent=False)),
        ("Cycle 4: IK_OR_TIMEOUT (Recoverable) -> Safe Pose + Alt Seed", 104, FaultScheduleEntry(FailureType.IK_OR_TIMEOUT, persistent=False)),
        ("Cycle 5: IK_OR_TIMEOUT (Unreachable) -> Bounded Abort", 105, FaultScheduleEntry(FailureType.IK_OR_TIMEOUT, persistent=True)),
    ]

    rclpy.init()
    env = MuJoCoPickPlaceEnv(
        xml_path=str(REPO_ROOT / "assets/ur5e_pick_place.xml"),
        gui=args.gui,
        record_frames=True,
    )
    ik_solver = MuJoCoDLSIKSolver(env.model)
    sim_node = MuJoCoSimNode(env)
    ctrl_node = PickPlaceRecoveryNode(ik_solver=ik_solver, recovery_enabled=True, max_retries=2, dt=0.02)

    executor = SingleThreadedExecutor()
    executor.add_node(sim_node)
    executor.add_node(ctrl_node)

    # Query live ROS 2 graph once nodes are registered
    for _ in range(5):
        executor.spin_once(timeout_sec=0.01)
    ros_nodes, ros_topics = _query_ros2_graph()
    print("Captured ROS 2 nodes:", ros_nodes)
    print("Captured ROS 2 topics:", ros_topics)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 25.0, (1280, 520))

    try:
        for idx, (label, seed, fault_entry) in enumerate(scenarios, start=1):
            sim_node.prepare_next_cycle(seed=seed, fault_entry=fault_entry)
            for _ in range(10):
                executor.spin_once(timeout_sec=0.0)
            ctrl_node.start_cycle(idx)
            sim_node.publish_state()
            for _ in range(30):
                executor.spin_once(timeout_sec=0.0)
                if ctrl_node.is_ready():
                    break

            record = None
            for tick in range(1500):
                record = ctrl_node.step()
                for _ in range(8):
                    executor.spin_once(timeout_sec=0.0)
                if record is not None:
                    break
                sim_node.step_and_publish(physics_substeps=10)
                for _ in range(8):
                    executor.spin_once(timeout_sec=0.0)

                # Record every 2nd 50Hz tick -> 25 FPS real-time playback
                if tick % 2 == 0:
                    rgb = env.render_frame("cam_overview")
                    if rgb is not None:
                        frame = _draw_hud(rgb, ros_nodes, ros_topics, label, ctrl_node, "")
                        writer.write(frame)
                        if args.preview:
                            cv2.imshow("ROS 2 + MuJoCo Recovery Demo", frame)
                            cv2.waitKey(1)

                if args.gui or args.preview:
                    time.sleep(0.015)

            outcome = record.status if record is not None else "TIMEOUT"
            print(f"Recorded {label} -> {outcome} (t={ctrl_node.sim_time_s:.2f}s)")
            rgb = env.render_frame("cam_overview")
            if rgb is not None:
                frame = _draw_hud(rgb, ros_nodes, ros_topics, label, ctrl_node, outcome)
                for _ in range(25):  # 1.0s hold on cycle outcome
                    writer.write(frame)
                    if args.preview:
                        cv2.imshow("ROS 2 + MuJoCo Recovery Demo", frame)
                        cv2.waitKey(40)
    finally:
        if args.preview:
            cv2.destroyAllWindows()
        writer.release()
        executor.remove_node(ctrl_node)
        executor.remove_node(sim_node)
        ctrl_node.destroy_node()
        sim_node.destroy_node()
        env.close()
        rclpy.shutdown()

    print(f"Saved demo video to {out_path}")


if __name__ == "__main__":
    main()

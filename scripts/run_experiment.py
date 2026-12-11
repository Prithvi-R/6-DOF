import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any

import rclpy
from rclpy.executors import SingleThreadedExecutor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.control.ik_solver import MuJoCoDLSIKSolver
from src.logging.cycle_logger import CycleLogger, CycleRecord
from src.ros2_nodes.controller_node import PickPlaceRecoveryNode
from src.ros2_nodes.sim_node import MuJoCoSimNode
from src.sim.mujoco_env import MuJoCoPickPlaceEnv, build_fault_schedule


def run_benchmark(
    run_name: str,
    num_cycles: int,
    seed: int,
    recovery_enabled: bool,
    max_retries: int = 2,
    gui: bool = False,
) -> Dict[str, Any]:
    env = MuJoCoPickPlaceEnv(xml_path=str(REPO_ROOT / "assets/ur5e_pick_place.xml"), gui=gui)
    ik_solver = MuJoCoDLSIKSolver(env.model)
    sim_node = MuJoCoSimNode(env)
    ctrl_node = PickPlaceRecoveryNode(
        ik_solver=ik_solver,
        recovery_enabled=recovery_enabled,
        max_retries=max_retries,
        dt=0.02,
    )

    executor = SingleThreadedExecutor()
    executor.add_node(sim_node)
    executor.add_node(ctrl_node)

    logger = CycleLogger(output_dir=str(REPO_ROOT / "results"), run_name=run_name)
    schedule = build_fault_schedule(num_cycles=num_cycles, seed=seed)

    try:
        for cycle_id in range(1, num_cycles + 1):
            sim_node.prepare_next_cycle(seed=seed * 1000 + cycle_id, fault_entry=schedule[cycle_id])
            for _ in range(10):
                executor.spin_once(timeout_sec=0.0)

            ctrl_node.start_cycle(cycle_id)
            sim_node.publish_state()

            # Drain ROS 2 callbacks until all 4 observation topics are fresh
            for _ in range(30):
                executor.spin_once(timeout_sec=0.0)
                if ctrl_node.is_ready():
                    break

            record = None
            max_ticks = 1500  # 30.0s hard safety cap per cycle
            for _ in range(max_ticks):
                record = ctrl_node.step()
                for _ in range(8):
                    executor.spin_once(timeout_sec=0.0)
                if record is not None:
                    break
                sim_node.step_and_publish(physics_substeps=10)
                for _ in range(8):
                    executor.spin_once(timeout_sec=0.0)
                if gui:
                    time.sleep(0.015)

            if record is None:
                record = CycleRecord(
                    cycle_id=cycle_id,
                    status="FAILED_AFTER_RETRIES",
                    failure_type="IK_OR_TIMEOUT",
                    recovery_attempts=ctrl_node.retries,
                    recovery_duration_s=0.0,
                    total_cycle_time_s=round(ctrl_node.sim_time_s, 3),
                    placed_verified=False,
                    timestamp=CycleRecord.now_iso(),
                    notes="Hard cycle tick limit reached",
                )

            logger.log(record)
            print(
                f"[{run_name}] Cycle {cycle_id:02d}/{num_cycles}: "
                f"{record.status:23s} | fault={record.failure_type:19s} | "
                f"retries={record.recovery_attempts} | t={record.total_cycle_time_s:.2f}s | "
                f"placed={record.placed_verified}"
            )
    finally:
        executor.remove_node(ctrl_node)
        executor.remove_node(sim_node)
        ctrl_node.destroy_node()
        sim_node.destroy_node()
        env.close()

    return logger.summarize()


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS 2 + MuJoCo Self-Recovering Pick-and-Place Benchmark")
    parser.add_argument("--cycles", type=int, default=50, help="Number of cycles per run (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for fault schedule")
    parser.add_argument("--max-retries", type=int, default=2, help="Max recovery retries per cycle")
    parser.add_argument("--mode", choices=["both", "baseline", "recovery"], default="both")
    parser.add_argument("--gui", action="store_true", help="Launch MuJoCo interactive viewer")
    args = parser.parse_args()

    rclpy.init()
    results: Dict[str, Any] = {}
    try:
        if args.mode in ("both", "baseline"):
            results["baseline"] = run_benchmark(
                run_name="baseline",
                num_cycles=args.cycles,
                seed=args.seed,
                recovery_enabled=False,
                max_retries=args.max_retries,
                gui=args.gui,
            )
        if args.mode in ("both", "recovery"):
            results["recovery"] = run_benchmark(
                run_name="recovery",
                num_cycles=args.cycles,
                seed=args.seed,
                recovery_enabled=True,
                max_retries=args.max_retries,
                gui=args.gui,
            )
    finally:
        rclpy.shutdown()

    summary_path = REPO_ROOT / "results" / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("BENCHMARK SUMMARY")
    print("=" * 68)
    print(json.dumps(results, indent=2))
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()

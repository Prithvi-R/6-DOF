# Self-Recovering 6-DOF Robo-Arm (ROS 2 + MuJoCo)

A **ROS 2 + MuJoCo** manipulation pipeline where a **6-DOF arm** with a **2-finger parallel gripper** executes **pick-and-place cycles**, detects grasp and transit failures, and executes a **deadlock-free bounded recovery state machine** without human intervention.

---

## Results Summary (50-Cycle Benchmark)

Both runs execute the exact same deterministic fault schedule, `seed=42` (`29` nominal cycles, `11` `MISSED_GRASP`, `6` `DROPPED_MID_TRANSIT`, `4` `IK_OR_TIMEOUT` - `1` recoverable near-boundary + `3` persistent unreachable).

| Metric | Baseline (No Recovery) | With Recovery (`MAX_RETRIES=2`) |
| :--- | :---: | :---: |
| **Success Rate** | **58.0%** (`29/50`) | **94.0%** (`47/50`) |
| First-Try Successes | 29 | 29 |
| Recovered Successes | 0 | **18** (`11` missed grasp, `6` mid-transit drop, `1` recoverable IK) |
| Failed After Retry Cap | 21 | 3 (unreachable IK)|
| Cycle Time (Mean) | 3.433s | 4.771s |
| Cycle Time (Median) | 3.800s | 3.880s |
| Cycle Time (p95) | 3.911s | 7.360s |
| Mean Recovery Duration | — | 3.850s |

## Cycle Reset & Fault Injection

- **Per-Cycle Reset:** At the start of each cycle (`prepare_next_cycle` / `env.reset_cycle`), MuJoCo resets `pos` and `vel`, returns the arm to `DEFAULT_HOME_Q` with the gripper open (`0.042`), and spawns `target_cube` in `PICK_ZONE_CENTER` with `±2.5cm` XY jitter (or at a near-boundary / out-of-reach pose when `IK_OR_TIMEOUT` is scheduled), stepping briefly so the cube settles.
- **No Mid-Cycle Sim Reset on Drop:** During `DROPPED_MID_TRANSIT` recovery, the simulation is not reset. After the block drops and settles, the controller opens the gripper, retracts to a safe pose, reads the live `/object_pose`, and plans a recovery pick from where the block actually landed.
- **Deterministic Fault Schedule:** `build_fault_schedule(num_cycles, seed)` uses a seeded(`np.random.default_rng(seed)`) to assign each cycle `NONE`, `MISSED_GRASP`, `DROPPED_MID_TRANSIT`, or `IK_OR_TIMEOUT` (recoverable or persistent), while each cycle uses `seed * 1000 + cycle_id` for initial cube jitter.
- **Runtime Fault Triggers:** `MISSED_GRASP` nudges `target_cube` by `+0.06m` in `y` when the EE nears it on descent; `DROPPED_MID_TRANSIT` opens the gripper for `0.20s` once lifted above and past `y > -0.05`. Non-persistent faults only inject on attempt `0`, while persistent `IK_OR_TIMEOUT` targets remain out of reach across retries and cleanly abort after `MAX_RETRIES`.



## Failure Type Breakdown

| Failure Type | Count (50 cycles) | Detection Signal | Recovery Behavior |
| :--- | :---: | :--- | :--- |
| `MISSED_GRASP` | 11 | Empty jaw gap (`< 0.022m`), object Z on table, or EE-object distance | Safe retract, re-query live `/object_pose`, re-approach & re-grasp (`11/11` recovered) |
| `DROPPED_MID_TRANSIT` | 6 | EE-object divergence (`> 0.085m`) or drop below transit clearance | Open gripper, retract & wait for block to settle (no sim reset), re-detect landed `/object_pose`, re-plan pick from fallen pose (`6/6` recovered) |
| `IK_OR_TIMEOUT` | 4 (`1` recoverable, `3` persistent) | DLS IK non-convergence or per-phase timeout (`> 3.5s`) | Move to safe recovery pose (`RECOVERY_READY_Q` / `DEFAULT_HOME_Q`), re-plan with alternate IK seeds & outward approach tilt (`1/1` recoverable solved; `3/3` unreachable cleanly aborted after `MAX_RETRIES=2`, `0` deadlocks) |

---

`Unreachable vs. Recoverable IK:` When an IK failure comes from a reachable/near-boundary pose or awkward seed, moving to a safe home pose and retrying with alternate seeds/approach angles can solve it. When the fault injects an out-of-workspace target (like [1.1, -0.52, 0.122] with a steady 0.358m pos_err), no IK seed can physically reach it, so the recovery state machine rightly stops after MAX_RETRIES=2 and logs FAILED_AFTER_RETRIES instead of looping endlessly.

## Architecture & State Machine

* **ROS 2 Nodes** (`rclpy`):
  * [sim_node.py](../6DOF-robo-arm/src/ros2_nodes/sim_node.py) (`MuJoCoSimNode`): steps [mujoco_env.py](../6DOF-robo-arm/src/sim/mujoco_env.py), publishes `/joint_states`, `/ee_pose`, `/object_pose`, `/gripper_state`, subscribes to `/arm_joint_cmd`, `/gripper_cmd`, `/sim/retry_notify`, and exposes `/sim/reset_cycle`.
  * [controller_node.py](../6DOF-robo-arm/src/ros2_nodes/controller_node.py) (`PickPlaceRecoveryNode`): runs the explicit state machine (`IDLE -> APPROACH_PICK -> DESCEND_PICK -> CLOSE_GRIP -> LIFT_VERIFY -> VERIFY_GRASP -> LIFT_TRANSIT -> APPROACH_PLACE -> RELEASE -> RETURN_SAFE`, plus `RETRACT_SAFE -> RETRY_OR_SKIP` on fault) using Jacobian DLS IK ([ik_solver.py](../6DOF-robo-arm/src/control/ik_solver.py)) and explicit detectors ([failure_detector.py](../6DOF-robo-arm/src/control/failure_detector.py)).
* **Structured Telemetry**:
  * [cycle_logger.py](../6DOF-robo-arm/src/logging/cycle_logger.py) writes per-cycle records to `results/baseline_cycles.{csv,jsonl}`, `results/recovery_cycles.{csv,jsonl}`, and aggregate stats to `results/summary.json`.

---

## Quick Quide 

### Prerequisites
* Ubuntu 24.04 with **ROS 2 Jazzy** (`/opt/ros/jazzy`)
* Python 3.12 with `mujoco>=3.1.0` and `numpy`

```bash
pip install --user --break-system-packages mujoco
```

### Run the 50-Cycle Baseline vs. Recovery Benchmark (Log Based)

```bash
source /opt/ros/jazzy/setup.bash
python3 scripts/run_experiment.py --cycles 50 --seed 42
```

### Run Interactive Viewer Demo

```bash
source /opt/ros/jazzy/setup.bash
python3 scripts/run_experiment.py --mode recovery --cycles 8 --seed 42 --gui
```

### Run Unit Tests

```bash
source /opt/ros/jazzy/setup.bash
python3 -m unittest discover -s tests -v
```

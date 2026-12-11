# Self-Recovering 6-DOF Robo-Arm (ROS 2 + MuJoCo)

A **ROS 2 + MuJoCo** manipulation pipeline where a **6-DOF arm** with a **2-finger parallel gripper** executes **pick-and-place cycles**, detects grasp and transit failures, and executes a **deadlock-free bounded recovery state machine** without human intervention.

---

## Results Summary (100-Cycle Benchmark)

Both runs execute the exact same deterministic fault schedule, `seed=42` (`69` nominal cycles, `19` `MISSED_GRASP`, `7` `DROPPED_MID_TRANSIT`, `5` `IK_OR_TIMEOUT` — `1` recoverable near-boundary + `4` persistent unreachable).

| Metric | Baseline (No Recovery) | With Recovery (`MAX_RETRIES=2`) |
| :--- | :---: | :---: |
| **Success Rate** | **69.0%** (`69/100`) | **96.0%** (`96/100`) |
| First-Try Successes | 69 | 69 |
| Recovered Successes | 0 | **27**  |
| Failed After Retry Cap | 31 | 4 |
| Cycle Time (Mean) | 3.583s | 4.588s |
| Cycle Time (Median) | 3.840s | 3.880s |
| Cycle Time (p95) | 3.92s | 7.361s |
| Mean Recovery Duration | — | 3.914s |
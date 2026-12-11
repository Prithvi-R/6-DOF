"""Structured per-cycle logger (JSONL + CSV) and summary statistics."""

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


@dataclass
class CycleRecord:
    """Single pick-and-place cycle telemetry record."""

    cycle_id: int
    status: str
    failure_type: str
    recovery_attempts: int
    recovery_duration_s: float
    total_cycle_time_s: float
    placed_verified: bool
    timestamp: str
    notes: str = ""

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class CycleLogger:
    """Appends CycleRecords to JSONL and CSV files and computes aggregate metrics."""

    FIELDNAMES = [
        "cycle_id",
        "status",
        "failure_type",
        "recovery_attempts",
        "recovery_duration_s",
        "total_cycle_time_s",
        "placed_verified",
        "timestamp",
        "notes",
    ]

    def __init__(self, output_dir: str = "results", run_name: str = "run") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / f"{run_name}_cycles.jsonl"
        self.csv_path = self.output_dir / f"{run_name}_cycles.csv"
        self.records: List[CycleRecord] = []

        # Initialize fresh files for this run
        self.jsonl_path.write_text("", encoding="utf-8")
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()

    def log(self, record: CycleRecord) -> None:
        self.records.append(record)
        row = asdict(record)

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(row)

    def summarize(self) -> Dict[str, Any]:
        """Compute aggregate success rate, cycle-time stats, and failure breakdown."""
        total = len(self.records)
        if total == 0:
            return {"total_cycles": 0}

        first_try = sum(1 for r in self.records if r.status == "SUCCESS_FIRST_TRY")
        after_rec = sum(1 for r in self.records if r.status == "SUCCESS_AFTER_RECOVERY")
        failed = sum(1 for r in self.records if r.status == "FAILED_AFTER_RETRIES")
        succeeded = first_try + after_rec

        times = np.array([r.total_cycle_time_s for r in self.records], dtype=np.float64)
        rec_times = [r.recovery_duration_s for r in self.records if r.recovery_attempts > 0]

        failure_counts: Dict[str, int] = {}
        for r in self.records:
            failure_counts[r.failure_type] = failure_counts.get(r.failure_type, 0) + 1

        return {
            "total_cycles": total,
            "success_count": succeeded,
            "success_rate_pct": round(100.0 * succeeded / total, 2),
            "success_first_try": first_try,
            "success_after_recovery": after_rec,
            "failed_after_retries": failed,
            "cycle_time_mean_s": round(float(np.mean(times)), 3),
            "cycle_time_median_s": round(float(np.median(times)), 3),
            "cycle_time_p95_s": round(float(np.percentile(times, 95)), 3),
            "recovery_events": len(rec_times),
            "recovery_time_mean_s": round(float(np.mean(rec_times)), 3) if rec_times else 0.0,
            "failure_breakdown": failure_counts,
        }

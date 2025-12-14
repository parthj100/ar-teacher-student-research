"""
Watchdog to ensure EGTEA 3-split run completes.

It will repeatedly run the split runner (which is resume-safe) until:
  results/egtea_3split_from_scratch/summary.json exists and has 3 splits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def is_done(root: Path) -> bool:
    summary = root / "results" / "egtea_3split_from_scratch" / "summary.json"
    if not summary.exists():
        return False
    try:
        data = json.loads(summary.read_text())
        splits = data.get("split_results", [])
        return len(splits) == 3
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sleep", type=int, default=30)
    parser.add_argument("--label-type", default="verb", choices=["verb", "action"])
    parser.add_argument("--teacher", default="large", choices=["base", "large"])
    parser.add_argument("--student", default="mobilenetv3_large")
    parser.add_argument("--teacher-epochs", type=int, default=2)
    parser.add_argument("--student-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--frames-per-clip", type=int, default=8)
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-test", type=int, default=500)
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    log_path = root / "results" / "egtea_3split_from_scratch_watchdog.log"

    cmd = [
        "python", "scripts/run_egtea_splits_from_scratch.py",
        "--label-type", args.label_type,
        "--teacher", args.teacher,
        "--student", args.student,
        "--teacher-epochs", str(args.teacher_epochs),
        "--student-epochs", str(args.student_epochs),
        "--batch-size", str(args.batch_size),
        "--frames-per-clip", str(args.frames_per_clip),
        "--max-train", str(args.max_train),
        "--max-test", str(args.max_test),
    ]

    while True:
        if is_done(root):
            with open(log_path, "a") as f:
                f.write("DONE: summary.json present with 3 splits. Exiting.\n")
            return

        with open(log_path, "a") as f:
            f.write(f"Running: {' '.join(cmd)}\n")

        # Run once (runner is resume-safe). Any failure -> sleep -> retry.
        try:
            subprocess.check_call(cmd, cwd=str(root))
        except Exception as e:
            with open(log_path, "a") as f:
                f.write(f"Runner failed: {e}\n")

        time.sleep(args.sleep)


if __name__ == "__main__":
    main()



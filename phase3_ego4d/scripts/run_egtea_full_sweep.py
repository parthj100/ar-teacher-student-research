"""
Run a comprehensive EGTEA Gaze+ experiment sweep.

Includes:
1) Baselines (no distill) for students
2) Distillation from (a) frozen-CLIP teacher (direct) and (b) trained teacher checkpoints
3) Verb (19) and Action (106) tasks (Action task run on split1 by default for runtime)
4) Ablations on split1-verb: frames_per_clip, image_size, and distillation loss weights.

All runs are resume-safe: if an output directory already contains a summary/training_history,
the run is skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def sh(cmd: str, cwd: Path, log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n")
        p = subprocess.Popen(cmd, cwd=str(cwd), shell=True, stdout=f, stderr=subprocess.STDOUT, text=True)
        code = p.wait()
    if code != 0:
        raise RuntimeError(f"Command failed ({code}). See log: {log}")


def exists_any(path: Path, names: list[str]) -> bool:
    return any((path / n).exists() for n in names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-test", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--teacher-epochs", type=int, default=10)
    parser.add_argument("--student-epochs", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="Use smaller epochs for quick sweep.")
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    log = root / "results" / "egtea_full_sweep.log"
    out = root / "results" / "egtea_full_sweep"
    out.mkdir(parents=True, exist_ok=True)

    teacher_epochs = 2 if args.quick else args.teacher_epochs
    student_epochs = 3 if args.quick else args.student_epochs

    students = ["mobilenetv3_large", "efficientnet_b1"]

    # ========= 1) Baselines, verb task, splits 1-3 =========
    for split in [1, 2, 3]:
        for student in students:
            out_dir = out / f"baseline_split{split}_verb_{student}"
            # Back-compat: older runs save into results/egtea_baseline/*
            legacy_dir = (
                root
                / "results"
                / "egtea_baseline"
                / f"split{split}_verb_{student}_T8_S224"
            )
            if exists_any(out_dir, ["training_history.json", "best_student.pt"]) or exists_any(
                legacy_dir, ["training_history.json", "best_student.pt"]
            ):
                continue
            cmd = (
                f"python scripts/train_baseline_egtea_gaze.py "
                f"--split-id {split} --label-type verb --student {student} "
                f"--epochs {student_epochs} --batch-size {args.batch_size} "
                f"--frames-per-clip 8 --image-size 224 "
                f"--max-train {args.max_train} --max-test {args.max_test} "
                f"--out-dir {out_dir.relative_to(root)}"
            )
            sh(cmd, root, log)

    # ========= 2) Distillation from trained teacher, verb task, splits 1-3 =========
    # Teacher configs: head-only (frozen) and partial unfreeze last 4 blocks
    teacher_modes = [
        {"name": "frozen", "unfreeze_last": 0},
        {"name": "unfreezeLast4", "unfreeze_last": 4},
    ]

    for split in [1, 2, 3]:
        for mode in teacher_modes:
            # Train teacher
            teacher_out = root / "results" / "egtea_teacher" / f"split{split}_verb_teacher-large_freezeclip-1_unfreezeLast-{mode['unfreeze_last']}"
            teacher_ckpt = teacher_out / "best_teacher.pt"
            if not teacher_ckpt.exists():
                cmd = (
                    f"python scripts/train_teacher_egtea_gaze.py "
                    f"--split-id {split} --label-type verb --teacher large --freeze-clip "
                    f"--unfreeze-last-blocks {mode['unfreeze_last']} "
                    f"--epochs {teacher_epochs} --batch-size {args.batch_size} "
                    f"--frames-per-clip 8 --max-train {args.max_train} --max-test {args.max_test} "
                    f"--lr-head 1e-4 --lr-clip 1e-5"
                )
                sh(cmd, root, log)

            # Distill students from that teacher
            for student in students:
                out_dir = out / f"distill_split{split}_verb_{student}_teacher-{mode['name']}"
                if exists_any(out_dir, ["training_history.json", "best_student.pt"]):
                    continue
                cmd = (
                    f"python scripts/train_student_from_teacher_egtea_gaze.py "
                    f"--teacher-ckpt {teacher_ckpt.relative_to(root)} "
                    f"--split-id {split} --label-type verb --teacher large --student {student} "
                    f"--epochs {student_epochs} --batch-size {args.batch_size} "
                    f"--frames-per-clip 8 --max-train {args.max_train} --max-test {args.max_test} "
                    f"--out-dir {out_dir.relative_to(root)} --run-name teacher-{mode['name']}"
                )
                sh(cmd, root, log)

    # ========= 3) Action task (106 classes), split 1 only (runtime) =========
    split = 1
    for mode in teacher_modes:
        teacher_out = root / "results" / "egtea_teacher" / f"split{split}_action_teacher-large_freezeclip-1_unfreezeLast-{mode['unfreeze_last']}"
        teacher_ckpt = teacher_out / "best_teacher.pt"
        if not teacher_ckpt.exists():
            cmd = (
                f"python scripts/train_teacher_egtea_gaze.py "
                f"--split-id {split} --label-type action --teacher large --freeze-clip "
                f"--unfreeze-last-blocks {mode['unfreeze_last']} "
                f"--epochs {teacher_epochs} --batch-size {args.batch_size} "
                f"--frames-per-clip 8 --max-train {args.max_train} --max-test {args.max_test} "
                f"--lr-head 1e-4 --lr-clip 1e-5"
            )
            sh(cmd, root, log)

        for student in students:
            out_dir = out / f"distill_split{split}_action_{student}_teacher-{mode['name']}"
            cmd = (
                f"python scripts/train_student_from_teacher_egtea_gaze.py "
                f"--teacher-ckpt {teacher_ckpt.relative_to(root)} "
                f"--split-id {split} --label-type action --teacher large --student {student} "
                f"--epochs {student_epochs} --batch-size {args.batch_size} "
                f"--frames-per-clip 8 --max-train {args.max_train} --max-test {args.max_test} "
                f"--out-dir {out_dir.relative_to(root)} --run-name teacher-{mode['name']}"
            )
            sh(cmd, root, log)

            out_dir = out / f"baseline_split{split}_action_{student}"
            legacy_dir = (
                root
                / "results"
                / "egtea_baseline"
                / f"split{split}_action_{student}_T8_S224"
            )
            if exists_any(out_dir, ["training_history.json", "best_student.pt"]) or exists_any(
                legacy_dir, ["training_history.json", "best_student.pt"]
            ):
                continue
            cmd = (
                f"python scripts/train_baseline_egtea_gaze.py "
                f"--split-id {split} --label-type action --student {student} "
                f"--epochs {student_epochs} --batch-size {args.batch_size} "
                f"--frames-per-clip 8 --image-size 224 "
                f"--max-train {args.max_train} --max-test {args.max_test} "
                f"--out-dir {out_dir.relative_to(root)}"
            )
            sh(cmd, root, log)

    # ========= 4) Ablations on split1 verb (fast, best student) =========
    # a) frames_per_clip
    for T in [1, 4, 8, 16]:
        cmd = (
            f"python scripts/train_egtea_gaze.py "
            f"--split-id 1 --label-type verb --student mobilenetv3_large --teacher large "
            f"--epochs {student_epochs} --batch-size {args.batch_size} "
            f"--frames-per-clip {T} --max-train {args.max_train} --max-test {args.max_test}"
        )
        sh(cmd, root, log)

    # b) image_size baseline (affects loader), run baseline only
    for S in [224, 160, 128]:
        cmd = (
            f"python scripts/train_baseline_egtea_gaze.py "
            f"--split-id 1 --label-type verb --student mobilenetv3_large "
            f"--epochs {student_epochs} --batch-size {args.batch_size} "
            f"--frames-per-clip 8 --image-size {S} "
            f"--max-train {args.max_train} --max-test {args.max_test}"
        )
        sh(cmd, root, log)

    # c) distillation loss ablation using existing teacher ckpt (split1 verb frozen)
    teacher_ckpt = root / "results" / "egtea_teacher" / "split1_verb_teacher-large_freezeclip-1_unfreezeLast-0" / "best_teacher.pt"
    if teacher_ckpt.exists():
        configs = [
            ("task_only", 0.0, 0.0, 1.0),
            ("task_resp", 0.0, 1.0, 1.0),
            ("task_feat", 0.5, 0.0, 1.0),
            ("full", 0.5, 1.0, 1.0),
        ]
        for name, a, b, g in configs:
            cmd = (
                f"python scripts/train_student_from_teacher_egtea_gaze.py "
                f"--teacher-ckpt {teacher_ckpt.relative_to(root)} "
                f"--split-id 1 --label-type verb --teacher large --student mobilenetv3_large "
                f"--epochs {student_epochs} --batch-size {args.batch_size} "
                f"--frames-per-clip 8 --max-train {args.max_train} --max-test {args.max_test} "
                f"--alpha {a} --beta {b} --gamma {g}"
            )
            sh(cmd, root, log)

    # Write a marker file
    (out / "DONE.txt").write_text("EGTEA full sweep completed.\n")

    print(f"✓ Sweep finished. Log: {log}")


if __name__ == "__main__":
    main()



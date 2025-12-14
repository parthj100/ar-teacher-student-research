"""
Render slide-ready metric tables as PNG images for the presentation.

Tables generated (from existing JSON results):
1) Accuracy + generalization table (best val, final train, gap, task meta)
2) Deployment table (latency, speedup, size, compression, bandwidth)
3) EGTEA 3-split table (teacher vs student best val acc per split + mean)

Outputs:
  results/presentation/tables/*.png
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "presentation" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Matplotlib needs a writable config/cache directory in some sandboxed environments.
# Set it before importing pyplot.
if not os.environ.get("MPLCONFIGDIR"):
    mpl_dir = ROOT / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import matplotlib.pyplot as plt


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _fmt_pct(x: Optional[float], ndigits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{ndigits}f}%"


def _fmt_ms(x: Optional[float], ndigits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{ndigits}f}"


def _fmt_mb(x: Optional[float], ndigits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{ndigits}f}"


def _fmt_x(x: Optional[float], ndigits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{ndigits}f}×"


def _fmt_int(x: Optional[int]) -> str:
    if x is None:
        return "—"
    return str(int(x))


def render_table_png(
    title: str,
    col_labels: Sequence[str],
    rows: Sequence[Sequence[str]],
    out_path: Path,
    *,
    fig_width: float = 12.5,
    fig_height: float = 4.8,
    font_size: int = 11,
) -> None:
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111)
    ax.axis("off")

    fig.text(
        0.5,
        0.98,
        title,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
    )

    # Place the table a bit lower to leave space for title
    table = ax.table(
        cellText=list(rows),
        colLabels=list(col_labels),
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.02, 0.02, 0.96, 0.88],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)

    # Header styling
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#EAEAEA")
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def build_accuracy_generalization_rows() -> Tuple[List[str], List[List[str]]]:
    comp = _read_json(RESULTS_DIR / "comprehensive_summary.json")
    exps = comp.get("experiments", {})

    col_labels = [
        "Experiment",
        "Dataset / Task",
        "#Classes",
        "Frames/clip",
        "Best Val Acc",
        "Final Train Acc",
        "Gap (Train−Val)",
    ]

    order = ["human_action_v3", "ego4d", "egohands", "unified"]
    pretty = {
        "human_action_v3": "Human Action v3",
        "ego4d": "Ego4D (small)",
        "egohands": "EgoHands",
        "unified": "Unified (EgoHands+Ego4D)",
    }

    rows: List[List[str]] = []
    for k in order:
        d = exps.get(k)
        if not d:
            continue
        rows.append(
            [
                pretty.get(k, k),
                f"{d.get('dataset','—')} / {d.get('task','—')}",
                _fmt_int(d.get("num_classes")),
                _fmt_int(d.get("frames_per_clip")),
                _fmt_pct(d.get("training", {}).get("best_val_acc"), 2),
                _fmt_pct(d.get("training", {}).get("final_train_acc"), 2),
                _fmt_pct(d.get("training", {}).get("train_val_gap"), 2),
            ]
        )

    return col_labels, rows


def build_deployment_rows() -> Tuple[List[str], List[List[str]]]:
    dep = _read_json(RESULTS_DIR / "deployment_metrics.json")

    col_labels = [
        "Experiment",
        "Teacher ms",
        "Student ms",
        "Speedup",
        "Teacher MB",
        "Student MB",
        "Compression",
        "BW saved / inf (KB)",
        "BW @30fps (MB/s)",
    ]

    order = ["human_action_v3", "ego4d", "egohands", "unified"]
    pretty = {
        "human_action_v3": "Human Action v3",
        "ego4d": "Ego4D (8 frames)",
        "egohands": "EgoHands (8 frames)",
        "unified": "Unified (8 frames)",
    }

    rows: List[List[str]] = []
    for k in order:
        d = dep.get(k)
        if not d:
            continue
        rows.append(
            [
                pretty.get(k, k),
                _fmt_ms(d.get("latency", {}).get("teacher", {}).get("mean_ms"), 2),
                _fmt_ms(d.get("latency", {}).get("student", {}).get("mean_ms"), 2),
                _fmt_x(d.get("latency", {}).get("speedup"), 2),
                _fmt_mb(d.get("model_size", {}).get("teacher_size_mb"), 1),
                _fmt_mb(d.get("model_size", {}).get("student_size_mb"), 2),
                _fmt_x(d.get("model_size", {}).get("compression_ratio"), 1),
                f"{(d.get('bandwidth', {}).get('bandwidth_saved_kb')):.0f}"
                if d.get("bandwidth", {}).get("bandwidth_saved_kb") is not None
                else "—",
                _fmt_mb(d.get("real_time_bandwidth", {}).get("fps_30_teacher_mb_per_sec"), 2),
            ]
        )

    return col_labels, rows


def build_egtea_splits_rows() -> Tuple[List[str], List[List[str]]]:
    summary_path = RESULTS_DIR / "egtea_3split_from_scratch" / "summary.json"
    if not summary_path.exists():
        return (
            ["Split", "Teacher best val acc", "Student best val acc"],
            [["(missing)", "—", "—"]],
        )

    s = _read_json(summary_path)
    split_results = s.get("split_results", [])

    col_labels = ["Split", "Teacher best val acc", "Student best val acc"]
    rows: List[List[str]] = []
    for r in split_results:
        rows.append(
            [
                str(r.get("split", "—")),
                f"{r.get('teacher_best_val_acc', '—'):.1f}%" if r.get("teacher_best_val_acc") is not None else "—",
                f"{r.get('student_best_val_acc', '—'):.1f}%" if r.get("student_best_val_acc") is not None else "—",
            ]
        )

    # Mean row
    rows.append(
        [
            "Mean",
            f"{s.get('teacher_mean_best_val_acc', 0.0):.2f}%",
            f"{s.get('student_mean_best_val_acc', 0.0):.2f}%",
        ]
    )

    return col_labels, rows


def main() -> None:
    # 1) Accuracy + generalization
    cols, rows = build_accuracy_generalization_rows()
    render_table_png(
        "Accuracy + Generalization (Best Val, Overfitting Gap)",
        cols,
        rows,
        OUT_DIR / "table_accuracy_generalization.png",
        fig_width=14.5,
        fig_height=4.6,
        font_size=10,
    )

    # 2) Deployment
    cols, rows = build_deployment_rows()
    render_table_png(
        "Deployment Metrics (Latency, Size, Bandwidth)",
        cols,
        rows,
        OUT_DIR / "table_deployment_metrics.png",
        fig_width=14.5,
        fig_height=4.6,
        font_size=10,
    )

    # 3) EGTEA cross-split
    cols, rows = build_egtea_splits_rows()
    render_table_png(
        "EGTEA Gaze+ (3 splits) — Teacher vs Student Best Val Accuracy",
        cols,
        rows,
        OUT_DIR / "table_egtea_3splits.png",
        fig_width=10.5,
        fig_height=4.2,
        font_size=11,
    )

    print(f"Saved tables to: {OUT_DIR}")


if __name__ == "__main__":
    main()



"""
Live training visualization demo for EGTEA Gaze+ (in-class demo friendly).

Opens a matplotlib window showing:
- sample frames from the current EGTEA clip
- prediction vs ground truth
- real-time loss + accuracy curves

Recommended for class:
  --epochs 1 --max-train 200 --max-test 50 --batch-size 4
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch

from data.egtea_gaze_loader import create_egtea_gaze_dataloaders
from models.clip_teacher import create_clip_teacher
from scripts.train_distill_custom import DistillableStudent
from scripts.train_with_visualization import VisualizedTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--egtea-root",
        type=str,
        default="",
        help="Path to EGTEA Gaze+ root folder. If not provided, uses $EGTEA_ROOT.",
    )
    ap.add_argument("--split-id", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--label-type", type=str, default="verb", choices=["verb", "action"])
    ap.add_argument("--teacher", type=str, default="base", choices=["base", "large"])
    ap.add_argument("--student", type=str, default="mobilenetv3", choices=["mobilenetv3", "mobilenetv3_large", "efficientnet_b0", "efficientnet_b1", "mobilevit_xxs"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--frames-per-clip", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=200)
    ap.add_argument("--max-test", type=int, default=50)
    ap.add_argument("--viz-every", type=int, default=10, help="Update the visualization every N batches")
    ap.add_argument("--pause", type=float, default=0.35, help="Seconds to pause after each viz update (slows it down)")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    egtea_root = args.egtea_root.strip() or __import__("os").environ.get("EGTEA_ROOT", "").strip()
    if not egtea_root:
        raise SystemExit(
            "EGTEA root not provided. Pass --egtea-root /path/to/EGTEA\\ Gaze+ "
            "or set environment variable EGTEA_ROOT."
        )

    print("\n" + "=" * 70)
    print("EGTEA Live Training Visualization Demo")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Split: {args.split_id} | Label: {args.label_type} | Teacher: {args.teacher} | Student: {args.student}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch_size} | Frames/clip: {args.frames_per_clip}")
    print(f"Max train/test clips: {args.max_train}/{args.max_test}")
    print("=" * 70)

    train_loader, val_loader, label_names = create_egtea_gaze_dataloaders(
        egtea_root=egtea_root,
        split_id=args.split_id,
        label_type=args.label_type,
        batch_size=args.batch_size,
        num_workers=0,
        image_size=224,
        frames_per_clip=args.frames_per_clip,
        max_train_samples=args.max_train,
        max_test_samples=args.max_test,
        seed=42,
    )

    # Provide label names to visualization
    try:
        train_loader.dataset.action_labels = label_names
        val_loader.dataset.action_labels = label_names
    except Exception:
        pass

    num_classes = len(label_names)
    teacher = create_clip_teacher(
        model_size=args.teacher,
        num_actions=num_classes,
        for_distillation=True,
        freeze_clip=True,
        use_temporal=True,
    ).to(device)

    teacher_embed_dim = getattr(teacher, "embed_dim", 512)
    student = DistillableStudent(
        model_name=args.student,
        num_actions=num_classes,
        teacher_embed_dim=teacher_embed_dim,
    ).to(device)

    print("\nA live window will open. Keep it visible during the demo.")
    trainer = VisualizedTrainer(
        teacher=teacher,
        student=student,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=5e-5,
        alpha=0.5,
        beta=1.0,
        gamma=1.0,
        temperature=3.0,
        output_dir="results/egtea_visual_demo",
        visualize=True,
        viz_every=args.viz_every,
        pause_seconds=args.pause,
        simple_ui=True,
    )

    trainer.train(num_epochs=args.epochs)


if __name__ == "__main__":
    main()



"""
Generate a slide-ready visualization of "what the model sees during training".

Creates:
- A single PNG panel showing sampled video frames + GT label + teacher vs student top-k
  + distillation loss components (feature/response/task) for that batch.
- Optionally, a short GIF cycling through a few clips.

Uses EGTEA Gaze+ cropped clips and split files.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except Exception:
    HAS_IMAGEIO = False

from data.egtea_gaze_loader import create_egtea_gaze_dataloaders
from models.clip_teacher import create_clip_teacher
from scripts.train_distill import DistillationLoss
from scripts.train_distill_custom import DistillableStudent


def denorm(img_chw: torch.Tensor) -> np.ndarray:
    """Tensor CHW normalized with imagenet -> uint8 HWC."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = img_chw.cpu() * std + mean
    x = torch.clamp(x, 0, 1)
    x = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return x


@torch.no_grad()
def load_ckpt(model: torch.nn.Module, ckpt_path: Path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=False)


def topk_from_logits(logits: torch.Tensor, k: int = 5):
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    idxs = probs.argsort()[-k:][::-1]
    return idxs, probs[idxs]


def make_panel(
    frames: torch.Tensor,  # (T,C,H,W)
    gt_idx: int,
    label_names: list[str],
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    losses: dict,
    out_path: Path,
    title: str,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    T = frames.shape[0]
    show = min(4, T)
    fig = plt.figure(figsize=(16, 9))

    # Frames grid (2x2)
    for i in range(show):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(denorm(frames[i]))
        ax.set_title(f"Frame {i+1}", fontsize=10)
        ax.axis("off")

    # Teacher top-k
    ax_t = fig.add_subplot(2, 4, 3)
    k = 5
    t_idxs, t_probs = topk_from_logits(teacher_logits, k=k)
    t_labels = [label_names[i] if i < len(label_names) else str(i) for i in t_idxs]
    ax_t.barh(range(k), t_probs[::-1] * 100, color="#95a5a6", edgecolor="black")
    ax_t.set_yticks(range(k))
    ax_t.set_yticklabels(t_labels[::-1], fontsize=9)
    ax_t.set_xlabel("Confidence (%)")
    ax_t.set_title("Teacher (CLIP) top-5", fontweight="bold")
    ax_t.set_xlim(0, 100)

    # Student top-k
    ax_s = fig.add_subplot(2, 4, 4)
    s_idxs, s_probs = topk_from_logits(student_logits, k=k)
    s_labels = [label_names[i] if i < len(label_names) else str(i) for i in s_idxs]
    ax_s.barh(range(k), s_probs[::-1] * 100, color="#2ecc71", edgecolor="black")
    ax_s.set_yticks(range(k))
    ax_s.set_yticklabels(s_labels[::-1], fontsize=9)
    ax_s.set_xlabel("Confidence (%)")
    ax_s.set_title("Student top-5", fontweight="bold")
    ax_s.set_xlim(0, 100)

    # Text box: GT + predictions + loss
    ax_txt = fig.add_subplot(2, 1, 2)
    ax_txt.axis("off")
    gt_name = label_names[gt_idx] if gt_idx < len(label_names) else str(gt_idx)
    pred_t = t_labels[0]
    pred_s = s_labels[0]
    txt = (
        f"{title}\n\n"
        f"Ground Truth: {gt_name}\n"
        f"Teacher Pred: {pred_t} ({t_probs[0]*100:.1f}%)\n"
        f"Student Pred: {pred_s} ({s_probs[0]*100:.1f}%)\n\n"
        f"Distillation Losses (this batch)\n"
        f"  Feature:  {losses['feature']:.4f}\n"
        f"  Response: {losses['response']:.4f}\n"
        f"  Task:     {losses['task']:.4f}\n"
        f"  Total:    {losses['total']:.4f}\n"
    )
    ax_txt.text(0.01, 0.95, txt, va="top", fontsize=13, family="monospace")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-id", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--label-type", type=str, default="verb", choices=["verb", "action"])
    ap.add_argument("--frames-per-clip", type=int, default=8)
    ap.add_argument("--num-panels", type=int, default=3, help="How many different clips to visualize")
    ap.add_argument("--out-dir", type=str, default="results/presentation/egtea_training_viz")
    ap.add_argument("--make-gif", action="store_true")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    egtea_root = "/Users/nypv/Desktop/ar-teacher-student-research/EGTEA Gaze+"

    # Small loader for visualization
    train_loader, _, label_names = create_egtea_gaze_dataloaders(
        egtea_root=egtea_root,
        split_id=args.split_id,
        label_type=args.label_type,
        batch_size=1,
        num_workers=0,
        image_size=224,
        frames_per_clip=args.frames_per_clip,
        max_train_samples=50,
        max_test_samples=10,
        seed=123,
    )
    num_classes = len(label_names)

    # Teacher + student checkpoints (use split-specific "from scratch" artifacts)
    teacher_ckpt = Path(f"results/egtea_teacher/split{args.split_id}_{args.label_type}_teacher-large_freezeclip-1/best_teacher.pt")
    student_ckpt = Path(f"results/egtea_from_scratch/split{args.split_id}_{args.label_type}_student-mobilenetv3_large_teacher-large/best_student.pt")

    teacher = create_clip_teacher(
        model_size="large",
        num_actions=num_classes,
        for_distillation=True,
        freeze_clip=True,
        use_temporal=True,
    ).to(device)
    load_ckpt(teacher, teacher_ckpt)
    teacher.eval()

    teacher_embed_dim = getattr(teacher, "embed_dim", 768)
    student = DistillableStudent(
        model_name="mobilenetv3_large",
        num_actions=num_classes,
        teacher_embed_dim=teacher_embed_dim,
    ).to(device)
    load_ckpt(student, student_ckpt)
    student.eval()

    criterion = DistillationLoss(alpha=0.5, beta=1.0, gamma=1.0, temperature=3.0)

    out_dir = Path(args.out_dir)
    frames_out = []

    it = iter(train_loader)
    for i in range(args.num_panels):
        batch = next(it)
        frames = batch["frames"].to(device)  # (1,T,C,H,W)
        label = int(batch["label"].item())
        clip_name = batch.get("clip", ["clip"])[0] if isinstance(batch.get("clip"), list) else batch.get("clip", "clip")

        with torch.no_grad():
            t_out = teacher(frames, return_features=True)
            s_out = student(frames, return_features=True)
            losses = criterion(
                student_logits=s_out["logits"],
                student_features=s_out["pooled_features"],
                teacher_logits=t_out["logits"],
                teacher_features=t_out["pooled_features"],
                labels=torch.tensor([label], device=device),
            )

        panel_path = out_dir / f"egtea_training_panel_{i+1}.png"
        make_panel(
            frames=frames[0],
            gt_idx=label,
            label_names=label_names,
            teacher_logits=t_out["logits"][0],
            student_logits=s_out["logits"][0],
            losses={k: float(v.item()) for k, v in losses.items()},
            out_path=panel_path,
            title=f"EGTEA Gaze+ ({args.label_type}) • Split {args.split_id} • Clip: {clip_name}",
        )

        if args.make_gif and HAS_IMAGEIO:
            frames_out.append(imageio.imread(panel_path))

    if args.make_gif and HAS_IMAGEIO and frames_out:
        gif_path = out_dir / "egtea_training_panels.gif"
        imageio.mimsave(gif_path, frames_out, duration=1.2)
        print(f"✓ Saved GIF: {gif_path}")

    print(f"✓ Saved panels to: {out_dir}")


if __name__ == "__main__":
    main()



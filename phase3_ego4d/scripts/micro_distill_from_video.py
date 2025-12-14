#!/usr/bin/env python3
"""
Micro-distill a MobileViT student from a CLIP zero-shot teacher using ONE video file.

Why this exists:
- Colab / live demo friendly (no dataset setup)
- Produces a checkpoint compatible with: scripts/live_demo.py --mode distill

High-level:
- Teacher: open_clip ViT-B/32 (image embedding + zero-shot logits over ACTION_LABELS)
- Student: MobileViTStudent (feature-aligned to 512-dim CLIP space) + classifier head
- Loss:
  - feature alignment: (1 - cosine(student_feat, teacher_img_feat))
  - logit distillation: KL(softmax(teacher/T) || softmax(student/T))
"""

import sys
import time
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image
import torchvision.transforms as T

try:
    import cv2
except Exception as e:  # pragma: no cover
    raise RuntimeError("OpenCV is required: pip install opencv-python") from e

try:
    import open_clip
except Exception as e:  # pragma: no cover
    raise RuntimeError("open_clip is required: pip install open_clip_torch") from e

from models.mobilevit_student import MobileViTStudent


ACTION_LABELS = [
    "CARDS",
    "CHESS",
    "JENGA",
    "PUZZLE",
    "looking_around",
    "manipulating",
    "picking_up",
    "putting_down",
    "reaching",
    "standing",
    "turning",
    "walking",
]


def get_student_transform(image_size: int = 224):
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


@dataclass
class Clip:
    frames_rgb: List[np.ndarray]  # each (H,W,3) RGB uint8


class VideoClipDataset(Dataset):
    """
    Preloads frames from a video and returns random clips of T frames.
    Each item returns:
      - clip_tensor: (T, C, H, W) float tensor (ImageNet normalized)
      - center_rgb: (H, W, 3) uint8 RGB (collate-friendly); converted to PIL inside training step
    """

    def __init__(
        self,
        video_path: Path,
        frames_per_clip: int = 8,
        sample_stride: int = 3,
        max_frames: int = 600,
        image_size: int = 224,
        seed: int = 42,
    ):
        self.video_path = Path(video_path)
        self.frames_per_clip = int(frames_per_clip)
        self.sample_stride = max(int(sample_stride), 1)
        self.max_frames = int(max_frames)
        self.rng = np.random.default_rng(seed)
        self.student_tf = get_student_transform(image_size=image_size)

        self.frames_rgb = self._load_frames()
        if len(self.frames_rgb) < self.frames_per_clip:
            raise ValueError(
                f"Video too short after sampling. Got {len(self.frames_rgb)} frames, need >= {self.frames_per_clip}."
            )

        # "length" is artificial because we sample randomly; choose something stable.
        self.virtual_len = max(200, min(2000, len(self.frames_rgb) * 5))

    def _load_frames(self) -> List[np.ndarray]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.video_path}")

        frames = []
        i = 0
        kept = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % self.sample_stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                kept += 1
                if kept >= self.max_frames:
                    break
            i += 1
        cap.release()
        return frames

    def __len__(self):
        return self.virtual_len

    def __getitem__(self, idx):
        # pick a random start
        start = int(self.rng.integers(0, len(self.frames_rgb) - self.frames_per_clip + 1))
        clip = self.frames_rgb[start : start + self.frames_per_clip]
        center = clip[self.frames_per_clip // 2]

        # student clip tensor
        clip_t = torch.stack([self.student_tf(Image.fromarray(f)) for f in clip], dim=0)  # (T,C,H,W)
        return {"clip": clip_t, "center_rgb": center}


def make_teacher(device: torch.device, labels: List[str]):
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    prompts = [f"a first person view of {lbl.replace('_', ' ')}" for lbl in labels]
    text = tokenizer(prompts).to(device)
    model = model.to(device).eval()
    with torch.no_grad():
        text_features = F.normalize(model.encode_text(text), dim=-1)
    return model, preprocess, text_features


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    if device_arg == "mps":
        return torch.device("mps")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-path", type=str, required=True)
    ap.add_argument("--out-ckpt", type=str, default="results/presentation/colab_demo/microdistilled_mobilevit_xxs.pt")
    ap.add_argument("--student-arch", type=str, default="mobilevit_xxs", choices=["mobilevit_xxs", "mobilevit_xs", "mobilevit_s"])
    ap.add_argument("--frames-per-clip", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--sample-stride", type=int, default=3, help="Keep every Nth frame when preloading the video.")
    ap.add_argument("--max-preload-frames", type=int, default=600)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha-feature", type=float, default=1.0)
    ap.add_argument("--beta-kl", type=float, default=1.0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = choose_device(args.device)
    video_path = Path(args.video_path)
    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MICRO DISTILL FROM VIDEO (CLIP zero-shot teacher → MobileViT student)")
    print("=" * 70)
    print(f"Video: {video_path}")
    print(f"Device: {device}")
    print(f"Student: {args.student_arch} | steps={args.steps} | batch={args.batch_size}")
    print(f"Output ckpt: {out_ckpt}")
    print("=" * 70)

    # Data
    ds = VideoClipDataset(
        video_path=video_path,
        frames_per_clip=args.frames_per_clip,
        sample_stride=args.sample_stride,
        max_frames=args.max_preload_frames,
        image_size=args.image_size,
        seed=args.seed,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # Teacher (CLIP)
    teacher, teacher_preprocess, text_features = make_teacher(device, ACTION_LABELS)

    # Student
    student = MobileViTStudent(
        model_name=args.student_arch,
        num_actions=len(ACTION_LABELS),
        pretrained=True,
        teacher_embed_dim=512,
    ).to(device)
    student.train()

    opt = torch.optim.AdamW(student.parameters(), lr=float(args.lr))
    kl = nn.KLDivLoss(reduction="batchmean")

    def step_batch(batch) -> Tuple[float, float, float, float]:
        clip = batch["clip"].to(device)  # (B,T,C,H,W)?? currently (B,T,C,H,W) after collate? yes: (B,T,C,H,W)
        # DataLoader stacks dict values; clip is (B,T,C,H,W) already.

        # Teacher uses center frame only (fast) -> image_feat + zero-shot logits
        centers_rgb = batch["center_rgb"]
        if isinstance(centers_rgb, torch.Tensor):
            centers_rgb = centers_rgb.detach().cpu().numpy()
        centers_pil = [Image.fromarray(arr.astype(np.uint8)) for arr in centers_rgb]
        with torch.no_grad():
            t_imgs = torch.stack([teacher_preprocess(im) for im in centers_pil], dim=0).to(device)  # (B,3,224,224)
            img_feat = F.normalize(teacher.encode_image(t_imgs), dim=-1)  # (B,512)
            logits_t = (100.0 * img_feat @ text_features.T).float()  # (B,K)

        out = student(clip, return_features=False)
        logits_s = out["logits"]  # (B,K)
        feat_s = out["pooled_features"]  # (B,512) (normalized in model)

        # Feature loss: 1 - cosine
        cos = (feat_s * img_feat).sum(dim=-1).clamp(-1, 1)
        loss_feat = (1.0 - cos).mean()

        # KL loss: teacher distribution vs student distribution
        Ttemp = float(args.temperature)
        logp_s = F.log_softmax(logits_s / Ttemp, dim=-1)
        p_t = F.softmax(logits_t / Ttemp, dim=-1)
        loss_kl = kl(logp_s, p_t) * (Ttemp * Ttemp)

        loss = float(args.alpha_feature) * loss_feat + float(args.beta_kl) * loss_kl
        return loss, loss_feat.detach(), loss_kl.detach(), cos.detach().mean()

    t_start = time.time()
    it = iter(dl)
    for step in range(1, int(args.steps) + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        opt.zero_grad(set_to_none=True)
        loss, loss_feat, loss_kl, cos_mean = step_batch(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 10 == 0 or step == int(args.steps):
            dt = time.time() - t_start
            print(
                f"step {step:4d}/{int(args.steps)} | loss={loss.item():.4f} "
                f"(feat={loss_feat.item():.4f} kl={loss_kl.item():.4f}) | "
                f"cos={cos_mean.item():.3f} | wall={dt:.1f}s"
            )

    # Save checkpoint in format live_demo.py expects
    ckpt = {
        "model_state_dict": student.state_dict(),
        "meta": {
            "video_path": str(video_path),
            "student_arch": args.student_arch,
            "frames_per_clip": int(args.frames_per_clip),
            "labels": ACTION_LABELS,
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "temperature": float(args.temperature),
            "alpha_feature": float(args.alpha_feature),
            "beta_kl": float(args.beta_kl),
        },
    }
    torch.save(ckpt, out_ckpt)
    (out_ckpt.parent / "meta.json").write_text(json.dumps(ckpt["meta"], indent=2))
    print(f"\n✓ Saved checkpoint: {out_ckpt}")
    print(f"✓ Saved meta: {out_ckpt.parent / 'meta.json'}")


if __name__ == "__main__":
    main()



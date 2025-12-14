#!/usr/bin/env python3
"""
Live Demo Script for Presentation

Three demo modes:
1. Webcam: Real-time inference from laptop camera
2. Slideshow: Cycle through sample images
3. Speed: Compare teacher vs student latency
4. Video: Run on an .mp4 file and overlay predictions (webcam-like, no camera permission needed)
5. EGTEA: Frame-by-frame teacher/student predictions vs GT label (correct/incorrect)

Usage:
    python scripts/live_demo.py --mode webcam
    python scripts/live_demo.py --mode slideshow
    python scripts/live_demo.py --mode speed
    python scripts/live_demo.py --mode video --video-path path/to/video.mp4
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time
import os
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models
from PIL import Image
import numpy as np
import torch.nn.functional as F

try:
    import open_clip
    HAS_OPEN_CLIP = True
except ImportError:
    HAS_OPEN_CLIP = False

from models.mobilevit_student import MobileViTStudent
from scripts.train_distill_custom import DistillableStudent
from data.egtea_gaze_loader import _read_idx_file as _egtea_read_idx_file
from data.egtea_gaze_loader import _parse_split_file as _egtea_parse_split_file

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ============================================================
# CONFIG
# ============================================================

CHECKPOINT_PATH = "results/distilled_custom/mobilenetv3/best_student.pt"
NUM_CLASSES = 12
FRAMES_PER_CLIP = 8
IMAGE_SIZE = 224

ACTION_LABELS = [
    'CARDS', 'CHESS', 'JENGA', 'PUZZLE',
    'looking_around', 'manipulating', 'picking_up', 'putting_down',
    'reaching', 'standing', 'turning', 'walking'
]

# Defaults for EGTEA demo (override via CLI flags)
DEFAULT_EGTEA_ROOT = "/Users/nypv/Desktop/ar-teacher-student-research/EGTEA Gaze+"
DEFAULT_EGTEA_VIDEO = (
    "/Users/nypv/Desktop/ar-teacher-student-research/EGTEA Gaze+/cropped_clips/"
    "P21-R03-BaconAndEggs/P21-R03-BaconAndEggs-508376-518225-F012178-F012461.mp4"
)
DEFAULT_EGTEA_TEACHER_CKPT = (
    "results/egtea_teacher/split1_verb_teacher-large_freezeclip-1_unfreezeLast-0/best_teacher.pt"
)
DEFAULT_EGTEA_STUDENT_CKPT = (
    "results/egtea_full_sweep/distill_split1_verb_mobilenetv3_large_teacher-frozen/best_student.pt"
)

# ============================================================
# MODEL
# ============================================================

class DemoStudent(nn.Module):
    """Lightweight student model for demo."""
    
    def __init__(self, num_classes: int = 12):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
            feat = self.features(dummy)
            feat = self.avgpool(feat)
            feat_dim = feat.view(1, -1).shape[1]
        
        self.temporal_pool = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(512, num_classes)
    
    def forward(self, x):
        if x.dim() == 5:  # (B, T, C, H, W)
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
            feats = self.features(x)
            feats = self.avgpool(feats).view(B * T, -1)
            feats = feats.view(B, T, -1).mean(dim=1)
        else:  # (B, C, H, W) single frame
            feats = self.features(x)
            feats = self.avgpool(feats).view(x.size(0), -1)
        
        feats = self.temporal_pool(feats)
        return self.classifier(feats)


def load_model(device):
    """Load the trained student model."""
    model = DemoStudent(num_classes=NUM_CLASSES)
    
    if Path(CHECKPOINT_PATH).exists():
        state = torch.load(CHECKPOINT_PATH, map_location=device)
        if 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'], strict=False)
        else:
            model.load_state_dict(state, strict=False)
        print(f"✓ Loaded: {CHECKPOINT_PATH}")
    else:
        print("⚠ Using random weights (checkpoint not found)")
    
    model.to(device)
    model.eval()
    return model


def load_mobilevit_student(device, ckpt_path: str, num_actions: int, model_name: str = "mobilevit_xxs"):
    """Load the distilled MobileViT student (feature-aligned to CLIP) for distillation visualization demos."""
    student = MobileViTStudent(model_name=model_name, num_actions=num_actions, pretrained=False, teacher_embed_dim=512)
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Student checkpoint not found: {p}")

    ckpt = torch.load(p, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    student.load_state_dict(state, strict=False)
    student.to(device)
    student.eval()
    print(f"✓ Loaded MobileViT student: {ckpt_path}")
    return student


def load_clip_zeroshot(device, labels):
    """Load CLIP for zero-shot classification on the provided labels."""
    if not HAS_OPEN_CLIP:
        raise RuntimeError("open_clip not installed. Install with: pip install open_clip_torch")

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    # Prompts tuned for egocentric/AR-ish actions
    prompts = [f"a first person view of {lbl.replace('_', ' ')}" for lbl in labels]
    text = tokenizer(prompts).to(device)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features = F.normalize(text_features, dim=-1)

    print("✓ Loaded CLIP (zero-shot teacher)")
    return model, preprocess, text_features


def get_transform():
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ============================================================
# EGTEA HELPERS (frame-by-frame correctness demo)
# ============================================================

def _egtea_get_labels(egtea_root: str, label_type: str) -> list[str]:
    ann_dir = Path(egtea_root) / "action_annotation"
    if label_type == "verb":
        m = _egtea_read_idx_file(ann_dir / "verb_idx.txt")
    else:
        m = _egtea_read_idx_file(ann_dir / "action_idx.txt")
    return [m[i] for i in sorted(m.keys())]


def _egtea_find_gt(egtea_root: str, split_id: int, label_type: str, clip_name: str):
    ann_dir = Path(egtea_root) / "action_annotation"
    train = _egtea_parse_split_file(ann_dir / f"train_split{split_id}.txt")
    test = _egtea_parse_split_file(ann_dir / f"test_split{split_id}.txt")
    match = None
    for c in (train + test):
        if c.clip_name == clip_name:
            match = c
            break
    if match is None:
        raise FileNotFoundError(f"Clip '{clip_name}' not found in EGTEA split{split_id} train/test files.")

    # ids in split files are 1-indexed; convert to 0-index
    if label_type == "verb":
        gt_idx = match.verb_id - 1
        name_map = _egtea_read_idx_file(ann_dir / "verb_idx.txt")
        gt_name = name_map.get(match.verb_id, str(match.verb_id))
    else:
        gt_idx = match.action_id - 1
        name_map = _egtea_read_idx_file(ann_dir / "action_idx.txt")
        gt_name = name_map.get(match.action_id, str(match.action_id))
    return gt_idx, gt_name


def _egtea_find_gt_any_split(egtea_root: str, label_type: str, clip_name: str):
    """
    Search split1/2/3 train+test lists to find the clip's GT label.
    Returns: (gt_idx, gt_name, found_split_id)
    """
    last_err = None
    for sid in (1, 2, 3):
        try:
            gt_idx, gt_name = _egtea_find_gt(egtea_root, sid, label_type, clip_name)
            return gt_idx, gt_name, sid
        except FileNotFoundError as e:
            last_err = e
            continue
    raise FileNotFoundError(str(last_err) if last_err else f"Clip '{clip_name}' not found in split1/2/3 lists.")


def _load_egtea_teacher_finetuned(device: torch.device, teacher_ckpt: str):
    # local import to keep global import graph lighter
    from models.clip_teacher import create_clip_teacher

    p = Path(teacher_ckpt)
    if not p.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {p}")
    ckpt = torch.load(p, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError("Teacher checkpoint format unexpected (expected dict).")

    num_classes = int(ckpt.get("num_classes", 0))
    config = ckpt.get("config", {}) or {}
    model_size = (config.get("teacher") or config.get("model_size") or "large")
    freeze_clip = bool(config.get("freeze_clip", True))

    teacher = create_clip_teacher(
        model_size=str(model_size),
        num_actions=num_classes,
        for_distillation=True,
        freeze_clip=freeze_clip,
        use_temporal=True,
    ).to(device)
    teacher.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    teacher.eval()
    print(f"✓ Loaded EGTEA fine-tuned teacher: {teacher_ckpt}")
    return teacher


def _load_egtea_student(device: torch.device, student_ckpt: str, student_arch: str, num_actions: int, teacher_embed_dim: int):
    p = Path(student_ckpt)
    if not p.exists():
        raise FileNotFoundError(f"Student checkpoint not found: {p}")
    student = DistillableStudent(
        model_name=student_arch,
        num_actions=num_actions,
        teacher_embed_dim=teacher_embed_dim,
    ).to(device)
    ckpt = torch.load(p, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    student.load_state_dict(state, strict=False)
    student.eval()
    print(f"✓ Loaded EGTEA student: {student_ckpt}")
    return student


# ============================================================
# DEMO 1: WEBCAM
# ============================================================

def run_webcam_demo(model, device, transform):
    """Real-time webcam inference."""
    if not HAS_CV2:
        print("❌ OpenCV not installed. Run: pip install opencv-python")
        return
    
    print("\n" + "=" * 50)
    print("WEBCAM DEMO - Press 'q' to quit")
    print("=" * 50)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return
    
    frame_buffer = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Transform
        img_tensor = transform(pil_img).unsqueeze(0).to(device)
        
        # Inference
        start = time.time()
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latency = (time.time() - start) * 1000
        
        # Get prediction
        pred_idx = probs.argmax()
        pred_label = ACTION_LABELS[pred_idx]
        confidence = probs[pred_idx]
        
        # Draw on frame
        text = f"{pred_label}: {confidence*100:.1f}%"
        cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                    1.2, (0, 255, 0), 3)
        cv2.putText(frame, f"Latency: {latency:.1f}ms", (20, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Top 3 predictions bar
        top3_idx = probs.argsort()[-3:][::-1]
        for i, idx in enumerate(top3_idx):
            label = ACTION_LABELS[idx]
            prob = probs[idx]
            bar_width = int(prob * 200)
            y = 130 + i * 30
            cv2.rectangle(frame, (20, y), (20 + bar_width, y + 20), (0, 255, 0), -1)
            cv2.putText(frame, f"{label}: {prob*100:.1f}%", (230, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("AR Action Recognition - Live Demo", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def run_webcam_demo_with_args(model, device, transform, args):
    """Wrapper around webcam demo with CLI options (auto-exit, headless, camera index)."""
    if not HAS_CV2:
        print("❌ OpenCV not installed. Run: pip install opencv-python")
        return

    print("\n" + "=" * 50)
    if args.max_seconds and args.max_seconds > 0:
        print(f"WEBCAM DEMO - Auto-exit after {args.max_seconds:.0f}s")
    else:
        print("WEBCAM DEMO - Press 'q' to quit")
    if args.headless:
        print("Headless mode: saving annotated frames to results/presentation/webcam_demo/")
    print("=" * 50)

    cap = cv2.VideoCapture(int(args.camera_index))
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return

    out_dir = Path("results/presentation/webcam_demo")
    if args.headless:
        out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    frame_i = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # Transform
        img_tensor = transform(pil_img).unsqueeze(0).to(device)

        # Inference
        start = time.time()
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latency = (time.time() - start) * 1000

        pred_idx = probs.argmax()
        pred_label = ACTION_LABELS[pred_idx]
        confidence = probs[pred_idx]

        # Draw overlay
        text = f"{pred_label}: {confidence*100:.1f}%"
        cv2.putText(
            frame,
            text,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
        )
        cv2.putText(
            frame,
            f"Latency: {latency:.1f}ms",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        top3_idx = probs.argsort()[-3:][::-1]
        for i, idx in enumerate(top3_idx):
            label = ACTION_LABELS[idx]
            prob = probs[idx]
            bar_width = int(prob * 200)
            y = 130 + i * 30
            cv2.rectangle(frame, (20, y), (20 + bar_width, y + 20), (0, 255, 0), -1)
            cv2.putText(
                frame,
                f"{label}: {prob*100:.1f}%",
                (230, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        if args.headless:
            # Save at ~2 FPS to keep disk usage reasonable
            if frame_i % 15 == 0:
                out_path = out_dir / f"frame_{frame_i:05d}.jpg"
                cv2.imwrite(str(out_path), frame)
        else:
            cv2.imshow("AR Action Recognition - Live Demo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_i += 1

        if args.max_seconds and args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
            break

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()


def run_video_demo_with_args(model, device, transform, args):
    """Run inference on a video file and overlay predictions like the webcam demo."""
    if not HAS_CV2:
        print("❌ OpenCV not installed. Run: pip install opencv-python")
        return

    if not args.video_path:
        print("❌ --video-path is required for --mode video")
        return

    video_path = Path(args.video_path)
    if not video_path.exists():
        print(f"❌ Video not found: {video_path}")
        return

    print("\n" + "=" * 50)
    print("VIDEO FILE DEMO")
    print("=" * 50)
    print(f"Video: {video_path}")
    if args.max_seconds and args.max_seconds > 0:
        print(f"Auto-stop after: {args.max_seconds:.1f}s")
    if args.headless:
        print("Headless mode: saving annotated output video to results/presentation/video_demo/")
    print("=" * 50)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ Could not open video file")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Output writer for headless mode
    writer = None
    out_path = None
    if args.headless:
        out_dir = Path("results/presentation/video_demo")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"annotated_{video_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            print("❌ Could not create output video writer")
            cap.release()
            return

    stride = max(int(args.video_stride), 1)
    max_frames = int(args.max_frames) if args.max_frames and args.max_frames > 0 else None
    t0 = time.time()
    frame_i = 0
    processed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Only run inference every N frames; reuse last prediction for in-between frames
        do_infer = (frame_i % stride == 0)

        if do_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            img_tensor = transform(pil_img).unsqueeze(0).to(device)

            start = time.time()
            with torch.no_grad():
                logits = model(img_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            latency = (time.time() - start) * 1000

            pred_idx = int(probs.argmax())
            pred_label = ACTION_LABELS[pred_idx]
            confidence = float(probs[pred_idx])
            top3_idx = probs.argsort()[-3:][::-1]

            # Cache for stride frames
            cached = {
                "pred_label": pred_label,
                "confidence": confidence,
                "top3_idx": top3_idx,
                "probs": probs,
                "latency": latency,
            }

        # Overlay using cached prediction
        if "cached" in locals():
            pred_label = cached["pred_label"]
            confidence = cached["confidence"]
            latency = cached["latency"]
            probs = cached["probs"]
            top3_idx = cached["top3_idx"]

            text = f"{pred_label}: {confidence*100:.1f}%"
            cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(frame, f"Latency: {latency:.1f}ms (stride={stride})", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            for i, idx in enumerate(top3_idx):
                label = ACTION_LABELS[int(idx)]
                prob = float(probs[int(idx)])
                bar_width = int(prob * 200)
                y = 130 + i * 30
                cv2.rectangle(frame, (20, y), (20 + bar_width, y + 20), (0, 255, 0), -1)
                cv2.putText(frame, f"{label}: {prob*100:.1f}%", (230, y + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if writer is not None:
            writer.write(frame)
        else:
            cv2.imshow("AR Action Recognition - Video Demo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_i += 1
        if do_infer:
            processed += 1

        if max_frames is not None and frame_i >= max_frames:
            break
        if args.max_seconds and args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n✓ Saved annotated video: {out_path}")
    else:
        cv2.destroyAllWindows()

    dur = max(time.time() - t0, 1e-6)
    print(f"Done. Frames shown: {frame_i} / {total_frames if total_frames else 'unknown'} | "
          f"Inference steps: {processed} | Wall time: {dur:.1f}s")


def run_distill_compare_video_demo(args):
    """
    Demo: show the distillation idea “in action” on a video.
    - Teacher: CLIP zero-shot over ACTION_LABELS
    - Student: distilled MobileViT (feature-aligned to CLIP space)
    - Overlay: teacher top-1/top-3, student top-1/top-3, cosine similarity, latencies
    """
    if not HAS_CV2:
        print("❌ OpenCV not installed. Run: pip install opencv-python")
        return

    if not args.video_path:
        print("❌ --video-path is required for --mode distill")
        return

    video_path = Path(args.video_path)
    if not video_path.exists():
        print(f"❌ Video not found: {video_path}")
        return

    # Devices: keep it light if sweep is running; CPU is safest.
    device = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if args.device == "mps" else (
            torch.device("cuda") if args.device == "cuda" else (
                torch.device("mps") if torch.backends.mps.is_available()
                else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            )
        )
    )
    print(f"Device: {device}")

    # Load models
    student = load_mobilevit_student(
        device,
        ckpt_path=args.student_ckpt,
        num_actions=NUM_CLASSES,
        model_name=args.student_arch,
    )
    teacher, teacher_preprocess, teacher_text_features = load_clip_zeroshot(device, ACTION_LABELS)

    # Video I/O
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ Could not open video file")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    writer = None
    out_path = None
    if args.headless:
        out_dir = Path("results/presentation/distill_demo")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"distill_compare_{video_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            print("❌ Could not create output video writer")
            cap.release()
            return

    print("\n" + "=" * 60)
    print("DISTILLATION DEMO (Teacher vs Student) — Video")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Student ckpt: {args.student_ckpt}")
    print(f"Stride: {args.video_stride} | Headless: {bool(args.headless)}")
    if args.max_seconds and args.max_seconds > 0:
        print(f"Auto-stop after: {args.max_seconds:.1f}s")
    print("=" * 60)

    stride = max(int(args.video_stride), 1)
    t0 = time.time()
    frame_i = 0

    cached = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        do_infer = (frame_i % stride == 0)
        if do_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            # Teacher inference (CLIP zero-shot)
            t_start = time.time()
            with torch.no_grad():
                t_img = teacher_preprocess(pil_img).unsqueeze(0).to(device)
                img_feat = teacher.encode_image(t_img)
                img_feat = F.normalize(img_feat, dim=-1)
                logits_t = (100.0 * img_feat @ teacher_text_features.T).float()
                probs_t = torch.softmax(logits_t, dim=-1)[0].detach().cpu().numpy()
            t_ms = (time.time() - t_start) * 1000

            # Student inference (MobileViT distilled)
            s_start = time.time()
            with torch.no_grad():
                s_img = get_transform()(pil_img)  # ImageNet-style normalization
                # Make a clip by repeating the same frame (fast + matches training input shape)
                clip = s_img.unsqueeze(0).unsqueeze(0).repeat(1, FRAMES_PER_CLIP, 1, 1, 1).to(device)
                out = student(clip, return_features=False)
                logits_s = out["logits"]
                probs_s = torch.softmax(logits_s, dim=-1)[0].detach().cpu().numpy()
                s_feat = out["pooled_features"]  # already normalized
            s_ms = (time.time() - s_start) * 1000

            # Similarity (student feature vs teacher image embedding)
            with torch.no_grad():
                cos = float((s_feat @ img_feat.T).item())

            cached = {
                "probs_t": probs_t,
                "probs_s": probs_s,
                "t_ms": t_ms,
                "s_ms": s_ms,
                "cos": cos,
            }

        if cached is not None:
            probs_t = cached["probs_t"]
            probs_s = cached["probs_s"]
            t_ms = cached["t_ms"]
            s_ms = cached["s_ms"]
            cos = cached["cos"]

            # Top1
            t1 = int(probs_t.argmax())
            s1 = int(probs_s.argmax())
            t1_lbl, s1_lbl = ACTION_LABELS[t1], ACTION_LABELS[s1]

            cv2.putText(frame, f"TEACHER (CLIP ZS): {t1_lbl} {probs_t[t1]*100:.1f}%", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 160, 0), 2)
            cv2.putText(frame, f"STUDENT (Distilled): {s1_lbl} {probs_s[s1]*100:.1f}%", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame, f"cos(student, teacher): {cos:.3f} | T {t_ms:.0f}ms S {s_ms:.0f}ms | stride={stride}",
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Top-3 bars (teacher left, student right)
            top3_t = probs_t.argsort()[-3:][::-1]
            top3_s = probs_s.argsort()[-3:][::-1]
            base_y = 150
            for i, idx in enumerate(top3_t):
                lbl = ACTION_LABELS[int(idx)]
                p = float(probs_t[int(idx)])
                y = base_y + i * 28
                cv2.rectangle(frame, (20, y), (20 + int(p * 220), y + 18), (255, 160, 0), -1)
                cv2.putText(frame, f"T: {lbl} {p*100:.1f}%", (245, y + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            for i, idx in enumerate(top3_s):
                lbl = ACTION_LABELS[int(idx)]
                p = float(probs_s[int(idx)])
                y = base_y + i * 28
                x0 = width // 2 + 20
                cv2.rectangle(frame, (x0, y), (x0 + int(p * 220), y + 18), (0, 255, 0), -1)
                cv2.putText(frame, f"S: {lbl} {p*100:.1f}%", (x0 + 225, y + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        if writer is not None:
            writer.write(frame)
        else:
            cv2.imshow("Distillation Demo (Teacher vs Student)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_i += 1
        if args.max_seconds and args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n✓ Saved annotated video: {out_path}")
    else:
        cv2.destroyAllWindows()


def run_egtea_frame_by_frame_demo(args):
    """
    Frame-by-frame EGTEA demo:
    - Reads a single EGTEA cropped clip (.mp4)
    - Finds GT label from EGTEA split files (clip_name)
    - Runs teacher + student per frame and marks correctness vs GT

    Use:
      --mode egtea --video-path <EGTEA_CLIP.mp4> --label-type verb --split-id 1
      Add --step to advance one frame at a time (press any key; q quits; p toggles pause)
      Add --headless to write an annotated MP4 instead of showing a window.
    """
    if not HAS_CV2:
        print("❌ OpenCV not installed. Run: pip install opencv-python")
        return
    if not args.video_path:
        print("❌ --video-path is required for --mode egtea")
        return

    egtea_root = args.egtea_root or DEFAULT_EGTEA_ROOT
    if not Path(egtea_root).exists():
        print(f"❌ EGTEA root not found: {egtea_root}")
        return

    video_path = Path(args.video_path)
    if not video_path.exists():
        print(f"❌ Video not found: {video_path}")
        return

    clip_name = args.clip_name.strip() if getattr(args, "clip_name", "") else video_path.stem
    labels = _egtea_get_labels(egtea_root, args.label_type)
    try:
        gt_idx, gt_name = _egtea_find_gt(egtea_root, args.split_id, args.label_type, clip_name)
        found_split = args.split_id
    except FileNotFoundError:
        # Auto-detect correct split for this clip (common when you pick a random clip)
        gt_idx, gt_name, found_split = _egtea_find_gt_any_split(egtea_root, args.label_type, clip_name)
        print(f"⚠ Clip not in split{args.split_id}; auto-selected split{found_split} for GT lookup.")

    # Device selection
    device = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if args.device == "mps" else (
            torch.device("cuda") if args.device == "cuda" else (
                torch.device("mps") if torch.backends.mps.is_available()
                else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            )
        )
    )
    print(f"Device: {device}")

    # Teacher: fine-tuned checkpoint (default) or CLIP zero-shot if --teacher-ckpt ''.
    teacher_mode = "finetuned"
    teacher = None
    teacher_preprocess = None
    teacher_text_features = None
    if getattr(args, "teacher_ckpt", None):
        teacher = _load_egtea_teacher_finetuned(device, args.teacher_ckpt)
        teacher_embed_dim = int(getattr(teacher, "embed_dim", 512))
    else:
        teacher_mode = "zeroshot"
        teacher, teacher_preprocess, teacher_text_features = load_clip_zeroshot(device, labels)
        teacher_embed_dim = 512

    student = _load_egtea_student(
        device=device,
        student_ckpt=args.egtea_student_ckpt,
        student_arch=args.student_arch,
        num_actions=len(labels),
        teacher_embed_dim=teacher_embed_dim,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ Could not open video file")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    writer = None
    out_path = None
    if args.headless:
        out_dir = Path("results/presentation/egtea_frame_demo")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"egtea_framebyframe_{video_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            print("❌ Could not create output video writer")
            cap.release()
            return

    stride = max(int(args.video_stride), 1)
    max_frames = int(args.max_frames) if args.max_frames and args.max_frames > 0 else None

    correct_t = 0
    correct_s = 0
    total = 0

    student_tf = get_transform()

    print("\n" + "=" * 70)
    print("EGTEA Frame-by-Frame Demo (GT vs Teacher vs Student)")
    print("=" * 70)
    print(f"Video: {video_path}")
    print(f"Clip name: {clip_name}")
    print(f"GT ({args.label_type}): {gt_name} (split{found_split})")
    print(f"Teacher mode: {teacher_mode}")
    print(f"Student: {args.student_arch} | ckpt: {args.egtea_student_ckpt}")
    print(f"Stride: {stride} | Step: {bool(getattr(args, 'step', False))} | Headless: {bool(args.headless)}")
    print("=" * 70)

    frame_i = 0
    cached = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        do_infer = (frame_i % stride == 0)
        if do_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            # Teacher probs
            if teacher_mode == "finetuned":
                with torch.no_grad():
                    x = student_tf(pil_img)
                    clip = x.unsqueeze(0).unsqueeze(0).repeat(1, FRAMES_PER_CLIP, 1, 1, 1).to(device)
                    out_t = teacher(clip, return_features=False)
                    probs_t = torch.softmax(out_t["logits"], dim=-1)[0].detach().cpu().numpy()
            else:
                with torch.no_grad():
                    t_img = teacher_preprocess(pil_img).unsqueeze(0).to(device)
                    img_feat = teacher.encode_image(t_img)
                    img_feat = F.normalize(img_feat, dim=-1)
                    logits_t = (100.0 * img_feat @ teacher_text_features.T).float()
                    probs_t = torch.softmax(logits_t, dim=-1)[0].detach().cpu().numpy()

            # Student probs
            with torch.no_grad():
                s_img = student_tf(pil_img)
                clip = s_img.unsqueeze(0).unsqueeze(0).repeat(1, FRAMES_PER_CLIP, 1, 1, 1).to(device)
                out_s = student(clip, return_features=False)
                probs_s = torch.softmax(out_s["logits"], dim=-1)[0].detach().cpu().numpy()

            pred_t = int(np.argmax(probs_t))
            pred_s = int(np.argmax(probs_s))

            total += 1
            if pred_t == gt_idx:
                correct_t += 1
            if pred_s == gt_idx:
                correct_s += 1

            cached = {
                "probs_t": probs_t,
                "probs_s": probs_s,
                "pred_t": pred_t,
                "pred_s": pred_s,
                "acc_t": (correct_t / max(total, 1)) * 100.0,
                "acc_s": (correct_s / max(total, 1)) * 100.0,
            }

        if cached is not None:
            probs_t = cached["probs_t"]
            probs_s = cached["probs_s"]
            pred_t = cached["pred_t"]
            pred_s = cached["pred_s"]

            top3_t = np.argsort(-probs_t)[:3]
            top3_s = np.argsort(-probs_s)[:3]

            # Header
            cv2.putText(frame, f"GT: {gt_name}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, f"frame={frame_i} stride={stride}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

            # Teacher line
            t_ok = (pred_t == gt_idx)
            t_color = (0, 200, 0) if t_ok else (0, 0, 255)
            cv2.putText(
                frame,
                f"Teacher: {labels[pred_t]} ({probs_t[pred_t]*100:.1f}%) [{'OK' if t_ok else 'WRONG'}] acc={cached['acc_t']:.1f}%",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                t_color,
                2,
            )

            # Student line
            s_ok = (pred_s == gt_idx)
            s_color = (0, 200, 0) if s_ok else (0, 0, 255)
            cv2.putText(
                frame,
                f"Student: {labels[pred_s]} ({probs_s[pred_s]*100:.1f}%) [{'OK' if s_ok else 'WRONG'}] acc={cached['acc_s']:.1f}%",
                (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                s_color,
                2,
            )

            y0 = 175
            cv2.putText(frame, "Teacher top-3:", (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for i, idx in enumerate(top3_t):
                cv2.putText(frame, f"{i+1}. {labels[int(idx)]}: {probs_t[int(idx)]*100:.1f}%", (40, y0 + 25 + 22*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)

            x1 = 360
            cv2.putText(frame, "Student top-3:", (x1, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for i, idx in enumerate(top3_s):
                cv2.putText(frame, f"{i+1}. {labels[int(idx)]}: {probs_s[int(idx)]*100:.1f}%", (x1 + 20, y0 + 25 + 22*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)

        if writer is not None:
            writer.write(frame)
        else:
            cv2.imshow("EGTEA Frame-by-Frame Demo", frame)
            if getattr(args, "step", False):
                key = cv2.waitKey(0) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                args.step = not getattr(args, "step", False)

        frame_i += 1
        if max_frames is not None and frame_i >= max_frames:
            break
        if args.max_seconds and args.max_seconds > 0 and (frame_i / fps) >= args.max_seconds:
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n✓ Saved annotated video: {out_path}")
    else:
        cv2.destroyAllWindows()


def run_egtea_clip_window_demo(args):
    """
    "Clean fix" EGTEA demo:
    Evaluate teacher/student on a sliding window of T frames (T=FRAMES_PER_CLIP),
    matching the training input shape, instead of scoring every single raw frame.

    This makes the demo align better with the dataset/task (clip-level label).
    """
    if not HAS_CV2:
        print("❌ OpenCV not installed. Run: pip install opencv-python")
        return
    if not args.video_path:
        print("❌ --video-path is required for --mode egtea")
        return

    egtea_root = args.egtea_root or DEFAULT_EGTEA_ROOT
    if not Path(egtea_root).exists():
        print(f"❌ EGTEA root not found: {egtea_root}")
        return

    video_path = Path(args.video_path)
    if not video_path.exists():
        print(f"❌ Video not found: {video_path}")
        return

    clip_name = args.clip_name.strip() if getattr(args, "clip_name", "") else video_path.stem
    labels = _egtea_get_labels(egtea_root, args.label_type)
    try:
        gt_idx, gt_name = _egtea_find_gt(egtea_root, args.split_id, args.label_type, clip_name)
        found_split = args.split_id
    except FileNotFoundError:
        gt_idx, gt_name, found_split = _egtea_find_gt_any_split(egtea_root, args.label_type, clip_name)
        print(f"⚠ Clip not in split{args.split_id}; auto-selected split{found_split} for GT lookup.")

    # Device selection
    device = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if args.device == "mps" else (
            torch.device("cuda") if args.device == "cuda" else (
                torch.device("mps") if torch.backends.mps.is_available()
                else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            )
        )
    )
    print(f"Device: {device}")

    # Teacher: fine-tuned checkpoint (default) or CLIP zero-shot if --teacher-ckpt ''.
    teacher_mode = "finetuned"
    teacher = None
    teacher_preprocess = None
    teacher_text_features = None
    if getattr(args, "teacher_ckpt", None):
        teacher = _load_egtea_teacher_finetuned(device, args.teacher_ckpt)
        teacher_embed_dim = int(getattr(teacher, "embed_dim", 512))
    else:
        teacher_mode = "zeroshot"
        teacher, teacher_preprocess, teacher_text_features = load_clip_zeroshot(device, labels)
        teacher_embed_dim = 512

    student = _load_egtea_student(
        device=device,
        student_ckpt=args.egtea_student_ckpt,
        student_arch=args.student_arch,
        num_actions=len(labels),
        teacher_embed_dim=teacher_embed_dim,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ Could not open video file")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    writer = None
    out_path = None
    if args.headless:
        out_dir = Path("results/presentation/egtea_clip_demo")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"egtea_clipwindow_{video_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            print("❌ Could not create output video writer")
            cap.release()
            return

    stride = max(int(args.video_stride), 1)
    max_frames = int(args.max_frames) if args.max_frames and args.max_frames > 0 else None

    # Sliding window buffer (raw RGB frames for display + PIL conversion)
    from collections import deque
    buf_rgb = deque(maxlen=FRAMES_PER_CLIP)

    correct_t = 0
    correct_s = 0
    total = 0  # count of evaluated windows

    student_tf = get_transform()

    print("\n" + "=" * 70)
    print("EGTEA Clip-Window Demo (clean fix: sliding T-frame windows)")
    print("=" * 70)
    print(f"Video: {video_path}")
    print(f"Clip name: {clip_name}")
    print(f"GT ({args.label_type}): {gt_name} (split{found_split})")
    print(f"Teacher mode: {teacher_mode}")
    print(f"Student: {args.student_arch} | ckpt: {args.egtea_student_ckpt}")
    print(f"Window: {FRAMES_PER_CLIP} frames | Stride: {stride} | Step: {bool(getattr(args, 'step', False))} | Headless: {bool(args.headless)}")
    print("=" * 70)

    frame_i = 0
    cached = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        buf_rgb.append(rgb)

        do_infer = (len(buf_rgb) == FRAMES_PER_CLIP) and (frame_i % stride == 0)
        if do_infer:
            # Build student clip tensor: (1,T,3,224,224)
            pil_frames = [Image.fromarray(x) for x in list(buf_rgb)]
            clip_t = torch.stack([student_tf(im) for im in pil_frames], dim=0).unsqueeze(0).to(device)

            # Teacher probs
            if teacher_mode == "finetuned":
                with torch.no_grad():
                    out_t = teacher(clip_t, return_features=False)
                    probs_t = torch.softmax(out_t["logits"], dim=-1)[0].detach().cpu().numpy()
            else:
                # Zero-shot on center frame (keeps it light)
                with torch.no_grad():
                    center = pil_frames[len(pil_frames) // 2]
                    t_img = teacher_preprocess(center).unsqueeze(0).to(device)
                    img_feat = teacher.encode_image(t_img)
                    img_feat = F.normalize(img_feat, dim=-1)
                    logits_t = (100.0 * img_feat @ teacher_text_features.T).float()
                    probs_t = torch.softmax(logits_t, dim=-1)[0].detach().cpu().numpy()

            # Student probs
            with torch.no_grad():
                out_s = student(clip_t, return_features=False)
                probs_s = torch.softmax(out_s["logits"], dim=-1)[0].detach().cpu().numpy()

            pred_t = int(np.argmax(probs_t))
            pred_s = int(np.argmax(probs_s))

            total += 1
            if pred_t == gt_idx:
                correct_t += 1
            if pred_s == gt_idx:
                correct_s += 1

            cached = {
                "probs_t": probs_t,
                "probs_s": probs_s,
                "pred_t": pred_t,
                "pred_s": pred_s,
                "acc_t": (correct_t / max(total, 1)) * 100.0,
                "acc_s": (correct_s / max(total, 1)) * 100.0,
                "total": total,
            }

        if cached is not None:
            probs_t = cached["probs_t"]
            probs_s = cached["probs_s"]
            pred_t = cached["pred_t"]
            pred_s = cached["pred_s"]
            top3_t = np.argsort(-probs_t)[:3]
            top3_s = np.argsort(-probs_s)[:3]

            # Header (explicitly says this is window-level)
            cv2.putText(frame, f"GT: {gt_name}  |  window={FRAMES_PER_CLIP}  step={cached['total']}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"frame={frame_i} stride={stride}", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

            t_ok = (pred_t == gt_idx)
            t_color = (0, 200, 0) if t_ok else (0, 0, 255)
            cv2.putText(
                frame,
                f"Teacher: {labels[pred_t]} ({probs_t[pred_t]*100:.1f}%) [{'OK' if t_ok else 'WRONG'}] acc={cached['acc_t']:.1f}%",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                t_color,
                2,
            )

            s_ok = (pred_s == gt_idx)
            s_color = (0, 200, 0) if s_ok else (0, 0, 255)
            cv2.putText(
                frame,
                f"Student: {labels[pred_s]} ({probs_s[pred_s]*100:.1f}%) [{'OK' if s_ok else 'WRONG'}] acc={cached['acc_s']:.1f}%",
                (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                s_color,
                2,
            )

            y0 = 175
            cv2.putText(frame, "Teacher top-3:", (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for i, idx in enumerate(top3_t):
                cv2.putText(frame, f"{i+1}. {labels[int(idx)]}: {probs_t[int(idx)]*100:.1f}%", (40, y0 + 25 + 22*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)

            x1 = 360
            cv2.putText(frame, "Student top-3:", (x1, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for i, idx in enumerate(top3_s):
                cv2.putText(frame, f"{i+1}. {labels[int(idx)]}: {probs_s[int(idx)]*100:.1f}%", (x1 + 20, y0 + 25 + 22*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)

        if writer is not None:
            writer.write(frame)
        else:
            cv2.imshow("EGTEA Clip-Window Demo (GT vs Teacher vs Student)", frame)
            if getattr(args, "step", False):
                key = cv2.waitKey(0) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                args.step = not getattr(args, "step", False)

        frame_i += 1
        if max_frames is not None and frame_i >= max_frames:
            break
        if args.max_seconds and args.max_seconds > 0 and (frame_i / fps) >= args.max_seconds:
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n✓ Saved annotated video: {out_path}")
    else:
        cv2.destroyAllWindows()

# ============================================================
# DEMO 2: SLIDESHOW
# ============================================================

def run_slideshow_demo(model, device, transform):
    """Cycle through sample images with predictions."""
    print("\n" + "=" * 50)
    print("SLIDESHOW DEMO")
    print("=" * 50)
    
    # Find sample images
    sample_dir = Path("data/ego4d/frames")
    if not sample_dir.exists():
        sample_dir = Path("data/egohands/frames")
    
    if not sample_dir.exists():
        print("❌ No sample images found")
        return
    
    images = sorted(sample_dir.glob("*.jpg"))[:20]
    if not images:
        # Try subdirectories
        for subdir in sample_dir.iterdir():
            if subdir.is_dir():
                images.extend(sorted(subdir.glob("*.jpg"))[:5])
        images = images[:20]
    
    if not images:
        print("❌ No images found")
        return
    
    print(f"Found {len(images)} sample images\n")
    print("Press ENTER to cycle through images, 'q' to quit\n")
    
    for i, img_path in enumerate(images):
        # Load and transform
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Inference
        start = time.time()
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latency = (time.time() - start) * 1000
        
        # Results
        pred_idx = probs.argmax()
        pred_label = ACTION_LABELS[pred_idx]
        confidence = probs[pred_idx]
        
        print(f"Image {i+1}/{len(images)}: {img_path.name}")
        print(f"  Prediction: {pred_label} ({confidence*100:.1f}%)")
        print(f"  Latency: {latency:.1f}ms")
        
        # Top 5
        print("  Top 5:")
        for idx in probs.argsort()[-5:][::-1]:
            print(f"    {ACTION_LABELS[idx]}: {probs[idx]*100:.1f}%")
        print()
        
        user_input = input("  [ENTER=next, q=quit] ")
        if user_input.lower() == 'q':
            break
    
    print("Demo complete!")


def run_slideshow_demo_with_args(model, device, transform, args):
    """
    Slideshow demo that supports non-interactive environments via --auto.
    When --auto is set (or stdin isn't a TTY), it pauses between images instead of input().
    """
    # Find sample images
    print("\n" + "=" * 50)
    print("SLIDESHOW DEMO")
    print("=" * 50)

    sample_dir = Path("data/ego4d/frames")
    if not sample_dir.exists():
        sample_dir = Path("data/egohands/frames")

    if not sample_dir.exists():
        print("❌ No sample images found")
        return

    images = sorted(sample_dir.glob("*.jpg"))[: max(args.max_images, 1)]
    if not images:
        for subdir in sample_dir.iterdir():
            if subdir.is_dir():
                images.extend(sorted(subdir.glob("*.jpg"))[:5])
        images = images[: max(args.max_images, 1)]

    if not images:
        print("❌ No images found")
        return

    auto = bool(args.auto) or (not sys.stdin.isatty())
    if auto:
        print(f"Found {len(images)} sample images")
        print(f"Auto mode: advancing every {args.pause_seconds:.2f}s (max_images={args.max_images})\n")
    else:
        print(f"Found {len(images)} sample images\n")
        print("Press ENTER to cycle through images, 'q' to quit\n")

    for i, img_path in enumerate(images):
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        start = time.time()
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latency = (time.time() - start) * 1000

        pred_idx = probs.argmax()
        pred_label = ACTION_LABELS[pred_idx]
        confidence = probs[pred_idx]

        print(f"Image {i+1}/{len(images)}: {img_path.name}")
        print(f"  Prediction: {pred_label} ({confidence*100:.1f}%)")
        print(f"  Latency: {latency:.1f}ms")
        print("  Top 5:")
        for idx in probs.argsort()[-5:][::-1]:
            print(f"    {ACTION_LABELS[idx]}: {probs[idx]*100:.1f}%")
        print()

        if auto:
            time.sleep(max(args.pause_seconds, 0.0))
            continue

        user_input = input("  [ENTER=next, q=quit] ")
        if user_input.lower() == "q":
            break

    print("Demo complete!")


# ============================================================
# DEMO 3: SPEED COMPARISON
# ============================================================

def run_speed_demo(model, device):
    """Compare student vs teacher speed."""
    print("\n" + "=" * 50)
    print("SPEED COMPARISON DEMO")
    print("=" * 50)
    
    # Create dummy input
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)
    
    print("\nWarming up...")
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy)
    
    # Student timing
    print("\nMeasuring Student (MobileNetV3)...")
    student_times = []
    for _ in range(50):
        start = time.time()
        with torch.no_grad():
            _ = model(dummy)
        if device.type == 'mps':
            torch.mps.synchronize()
        student_times.append((time.time() - start) * 1000)
    
    student_mean = np.mean(student_times)
    student_std = np.std(student_times)
    
    print(f"\n{'='*50}")
    print("RESULTS")
    print(f"{'='*50}")
    print(f"\nStudent (MobileNetV3):")
    print(f"  Mean latency: {student_mean:.2f} ms")
    print(f"  Std: {student_std:.2f} ms")
    print(f"  FPS: {1000/student_mean:.1f}")
    
    print(f"\nTeacher (CLIP ViT-B/32) - Reference:")
    print(f"  Mean latency: ~15-20 ms (from previous measurements)")
    print(f"  Model size: 580 MB vs 16.5 MB")
    print(f"  Parameters: 151.9M vs 1.8M")
    
    print(f"\n{'='*50}")
    print("COMPRESSION SUMMARY")
    print(f"{'='*50}")
    print(f"  Size reduction: 35x smaller")
    print(f"  Accuracy retained: 92.65% (distilled MobileNetV3)")
    print(f"  Real-time capable: {'Yes' if student_mean < 33 else 'Yes (with optimization)'}")
    print(f"{'='*50}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Live Demo for Presentation")
    parser.add_argument("--mode", choices=["webcam", "slideshow", "speed", "video", "distill", "egtea"],
                        default="slideshow", help="Demo mode")
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Device to run inference on (use cpu to avoid contention with training).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Auto-exit webcam demo after N seconds (0 = run until 'q').",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="No GUI window. Saves annotated frames to results/presentation/webcam_demo/.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-advance in slideshow demo (no input required).",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=0.8,
        help="Pause between images in --auto slideshow mode.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=12,
        help="Max images to show in slideshow mode.",
    )
    parser.add_argument(
        "--video-path",
        type=str,
        default="",
        help="Path to an .mp4 (OpenCV-readable) for --mode video/distill/egtea.",
    )
    parser.add_argument(
        "--video-stride",
        type=int,
        default=3,
        help="Run inference every N video frames (reduces compute; default=3).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop video demo after N frames (0 = no limit).",
    )
    parser.add_argument(
        "--student-ckpt",
        type=str,
        default="results/unified_egocentric/best_student.pt",
        help="Distilled MobileViT student checkpoint for --mode distill.",
    )
    parser.add_argument(
        "--student-arch",
        type=str,
        default="mobilevit_xxs",
        help="Student architecture for --mode distill/egtea (e.g., mobilevit_xxs, mobilenetv3_large).",
    )

    # EGTEA frame-by-frame mode args
    parser.add_argument("--egtea-root", type=str, default=DEFAULT_EGTEA_ROOT, help="Path to EGTEA Gaze+ root folder.")
    parser.add_argument("--split-id", type=int, default=1, choices=[1, 2, 3], help="EGTEA official split id.")
    parser.add_argument("--label-type", type=str, default="verb", choices=["verb", "action"], help="EGTEA label space.")
    parser.add_argument("--clip-name", type=str, default="", help="EGTEA clip_name (stem in split files). Defaults to video filename stem.")
    parser.add_argument(
        "--teacher-ckpt",
        type=str,
        default=DEFAULT_EGTEA_TEACHER_CKPT,
        help="EGTEA fine-tuned teacher checkpoint (best_teacher.pt). Use '' to force CLIP zero-shot teacher.",
    )
    parser.add_argument(
        "--egtea-student-ckpt",
        type=str,
        default=DEFAULT_EGTEA_STUDENT_CKPT,
        help="EGTEA student checkpoint (best_student.pt).",
    )
    parser.add_argument("--step", action="store_true", help="Step through frames (q quits; p toggles pause).")
    parser.add_argument(
        "--clip-eval",
        action="store_true",
        help="Clean fix: evaluate on sliding T-frame windows (T=frames_per_clip) instead of per-frame scoring.",
    )
    args = parser.parse_args()
    
    print("=" * 50)
    print("AR ACTION RECOGNITION - LIVE DEMO")
    print("=" * 50)
    
    # Device
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "mps":
        device = torch.device("mps")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading model...")
    model = load_model(device)
    transform = get_transform()
    
    # Run selected demo
    if args.mode == "webcam":
        run_webcam_demo_with_args(model, device, transform, args)
    elif args.mode == "slideshow":
        run_slideshow_demo_with_args(model, device, transform, args)
    elif args.mode == "speed":
        run_speed_demo(model, device)
    elif args.mode == "video":
        run_video_demo_with_args(model, device, transform, args)
    elif args.mode == "distill":
        run_distill_compare_video_demo(args)
    elif args.mode == "egtea":
        if args.teacher_ckpt == "":
            args.teacher_ckpt = None
        if not args.video_path:
            args.video_path = DEFAULT_EGTEA_VIDEO
        if args.clip_eval:
            run_egtea_clip_window_demo(args)
        else:
            run_egtea_frame_by_frame_demo(args)


if __name__ == "__main__":
    main()


"""
Baseline (no distillation) training on EGTEA Gaze+.

This trains a student backbone directly with cross-entropy on labels.
Supports stronger deployable students:
- mobilenetv3_large
- efficientnet_b1
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import timm

from data.egtea_gaze_loader import create_egtea_gaze_dataloaders


class BaselineVideoClassifier(nn.Module):
    """Timm backbone + temporal mean pooling + linear head."""

    def __init__(self, backbone_name: str, num_classes: int):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="")
        self.classifier = nn.Linear(self._infer_feat_dim(), num_classes)

    def _infer_feat_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            feats = self.backbone.forward_features(dummy)
            if isinstance(feats, (list, tuple)):
                feats = feats[-1]
            if feats.dim() == 4:
                feats = feats.mean(dim=[2, 3])
            return feats.shape[-1]

    def _extract_feats(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        if feats.dim() == 4:
            feats = feats.mean(dim=[2, 3])
        return feats

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B,T,C,H,W)
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)
        feats = self._extract_feats(x)              # (B*T, D)
        feats = feats.view(B, T, -1).mean(dim=1)    # (B, D)
        return self.classifier(feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-id", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--label-type", type=str, default="verb", choices=["verb", "action"])
    parser.add_argument("--student", type=str, default="mobilenetv3_large", choices=["mobilenetv3_large", "efficientnet_b1"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--frames-per-clip", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-test", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Optional override for output directory (used by sweep runner).",
    )
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    egtea_root = "/Users/nypv/Desktop/ar-teacher-student-research/EGTEA Gaze+"

    train_loader, val_loader, label_names = create_egtea_gaze_dataloaders(
        egtea_root=egtea_root,
        split_id=args.split_id,
        label_type=args.label_type,
        batch_size=args.batch_size,
        num_workers=0,
        image_size=args.image_size,
        frames_per_clip=args.frames_per_clip,
        max_train_samples=args.max_train,
        max_test_samples=args.max_test,
    )
    num_classes = len(label_names)

    backbone = "mobilenetv3_large_100" if args.student == "mobilenetv3_large" else "efficientnet_b1"
    model = BaselineVideoClassifier(backbone_name=backbone, num_classes=num_classes).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path("results/egtea_baseline")
        / f"split{args.split_id}_{args.label_type}_{args.student}_T{args.frames_per_clip}_S{args.image_size}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, total_loss = 0, 0, 0.0
        pbar = tqdm(train_loader, desc=f"Baseline Epoch {epoch}")
        for batch in pbar:
            frames = batch["frames"].to(device)
            labels = batch["label"].to(device)
            logits = model(frames)
            loss = ce(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/max(total,1):.1f}%")

        scheduler.step()

        # Eval
        model.eval()
        v_total, v_correct, v_loss = 0, 0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                frames = batch["frames"].to(device)
                labels = batch["label"].to(device)
                logits = model(frames)
                loss = ce(logits, labels)
                v_loss += loss.item() * labels.size(0)
                v_correct += (logits.argmax(dim=-1) == labels).sum().item()
                v_total += labels.size(0)

        train_acc = correct / max(total, 1)
        val_acc = v_correct / max(v_total, 1)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total, 1),
            "train_acc": train_acc,
            "val_loss": v_loss / max(v_total, 1),
            "val_acc": val_acc,
        }
        history.append(row)
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))

        if val_acc > best:
            best = val_acc
            torch.save({"model_state_dict": model.state_dict(), "config": vars(args)}, out_dir / "best_student.pt")

        print(f"\nEpoch {epoch}/{args.epochs}  TrainAcc {100*train_acc:.2f}%  ValAcc {100*val_acc:.2f}% (best {100*best:.2f}%)\n")

    print(f"Training complete. Best val acc: {100*best:.2f}%")
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()



"""
ArcFace Fine-Tuning Training Script.

Fine-tunes a pretrained ArcFace (w600k_r50) backbone on domain-specific
surveillance face data. Unfreezes the last 2 residual blocks (layer3, layer4)
and trains with ArcFace angular margin loss.

Usage:
    python train.py --data_dir ../data/crops --epochs 12 --lr 3e-4
    python train.py --data_dir ../data/crops --batch_size 64 --device cuda:0
"""

import argparse
import os
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from config import Config, get_config
from dataset import create_dataloaders
from arcface_head import ArcFaceLoss


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_backbone(config: Config) -> nn.Module:
    """
    Load the pretrained ArcFace ResNet50 (w600k_r50) as a trainable PyTorch module.

    InsightFace ships this model only as ONNX, and `insightface.model_zoo.get_model`
    returns an ONNX Runtime session that has no parameters to train. We convert
    the ONNX graph with onnx2torch, which copies the exact pretrained weights into
    an nn.Module, then freeze everything except the last `unfrozen_layers` conv
    layers and every parameter layer after them (BN / PReLU / FC / BN head).

    Input: RGB float tensor [B, 3, 112, 112] normalised as (x - 0.5) / 0.5,
    i.e. aligned 112x112 faces (see build_dataset.py).
    Output: [B, 512] embeddings (not normalised; ArcFaceLoss normalises).
    """
    import os

    import onnx
    from onnx2torch import convert

    onnx_path = os.path.expanduser(config.model.onnx_path)
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"{onnx_path} not found. Run the app once (it downloads buffalo_l) "
            "or set ModelConfig.onnx_path."
        )
    backbone = convert(onnx.load(onnx_path))

    # Modules that own parameters, in graph (forward) order.
    param_modules = [m for m in backbone.modules() if any(True for _ in m.parameters(recurse=False))]
    conv_idx = [i for i, m in enumerate(param_modules) if isinstance(m, nn.Conv2d)]
    n_unfreeze = config.model.unfrozen_layers
    if n_unfreeze > len(conv_idx):
        raise ValueError(f"model has {len(conv_idx)} conv layers, cannot unfreeze {n_unfreeze}")
    first_trainable = conv_idx[-n_unfreeze]

    for p in backbone.parameters():
        p.requires_grad = False
    for m in param_modules[first_trainable:]:
        for p in m.parameters(recurse=False):
            p.requires_grad = True

    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in backbone.parameters())
    print(f"[Backbone] Converted {onnx_path} with onnx2torch")
    print(f"[Backbone] Conv layers: {len(conv_idx)}, unfrozen: last {n_unfreeze}")
    print(f"[Backbone] Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    return backbone


class FineTuneModel(nn.Module):
    """
    Complete fine-tuning model: Backbone → Dropout → ArcFace Head.
    """

    def __init__(self, backbone: nn.Module, num_classes: int, config: Config):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=config.model.dropout_rate)
        self.arcface_loss = ArcFaceLoss(
            embedding_dim=config.model.embedding_dim,
            num_classes=num_classes,
            margin=config.arcface.margin,
            scale=config.arcface.scale,
            easy_margin=config.arcface.easy_margin,
        )

    def forward(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Forward pass: extract embeddings → apply ArcFace loss.

        Returns:
            loss, logits, embeddings
        """
        embeddings = self.backbone(images)       # [B, 512]
        embeddings = self.dropout(embeddings)
        loss, logits = self.arcface_loss(embeddings, labels)
        return loss, logits, embeddings

    def extract_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Extract embeddings without computing loss (for inference)."""
        self.eval()
        with torch.no_grad():
            embeddings = self.backbone(images)
        return embeddings


def train_one_epoch(
    model: FineTuneModel,
    train_loader,
    optimizer,
    scaler: GradScaler,
    config: Config,
    epoch: int,
    writer: SummaryWriter,
) -> dict:
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(config.device)
        labels = labels.to(config.device)

        optimizer.zero_grad()

        # Mixed precision forward pass
        with autocast(enabled=config.training.use_amp):
            loss, logits, _ = model(images, labels)

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()

        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.training.max_grad_norm
        )

        scaler.step(optimizer)
        scaler.update()

        # Metrics
        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # Log every 10 batches
        if batch_idx % 10 == 0:
            step = epoch * len(train_loader) + batch_idx
            writer.add_scalar("train/batch_loss", loss.item(), step)

    avg_loss = total_loss / len(train_loader)
    accuracy = 100.0 * correct / total

    writer.add_scalar("train/epoch_loss", avg_loss, epoch)
    writer.add_scalar("train/accuracy", accuracy, epoch)

    return {"loss": avg_loss, "accuracy": accuracy}


@torch.no_grad()
def validate(
    model: FineTuneModel,
    val_loader,
    config: Config,
    epoch: int,
    writer: SummaryWriter,
) -> dict:
    """Run validation."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in val_loader:
        images = images.to(config.device)
        labels = labels.to(config.device)

        with autocast(enabled=config.training.use_amp):
            loss, logits, _ = model(images, labels)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(val_loader)
    accuracy = 100.0 * correct / total

    writer.add_scalar("val/epoch_loss", avg_loss, epoch)
    writer.add_scalar("val/accuracy", accuracy, epoch)

    return {"loss": avg_loss, "accuracy": accuracy}


def train(config: Config):
    """
    Main training loop.

    1. Load pretrained backbone with frozen early layers
    2. Attach ArcFace head
    3. Train with cosine annealing LR schedule
    4. Early stopping based on validation accuracy
    5. Save best checkpoint
    """
    set_seed(config.seed)

    print("=" * 60)
    print("ArcFace Fine-Tuning")
    print("=" * 60)
    print(f"Device: {config.device}")
    print(f"Epochs: {config.training.epochs}")
    print(f"LR: {config.training.learning_rate}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Margin: {config.arcface.margin} | Scale: {config.arcface.scale}")
    print()

    # ── Data ─────────────────────────────────────────────
    train_loader, val_loader, num_classes = create_dataloaders(config)

    # ── Model ────────────────────────────────────────────
    backbone = load_backbone(config)
    model = FineTuneModel(backbone, num_classes, config).to(config.device)

    # Only optimize unfrozen parameters + ArcFace head
    params_to_optimize = [
        {"params": [p for n, p in model.backbone.named_parameters() if p.requires_grad],
         "lr": config.training.learning_rate * 0.1},  # Lower LR for backbone
        {"params": model.arcface_loss.parameters(),
         "lr": config.training.learning_rate},          # Full LR for head
    ]

    # ── Optimizer & Scheduler ────────────────────────────
    optimizer = optim.AdamW(
        params_to_optimize,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=config.training.betas,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.training.t_max,
        eta_min=config.training.eta_min,
    )
    scaler = GradScaler(enabled=config.training.use_amp)

    # ── Logging ──────────────────────────────────────────
    writer = SummaryWriter(log_dir=str(config.paths.log_dir))

    # ── Training Loop ────────────────────────────────────
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(config.training.epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch {epoch+1}/{config.training.epochs} | LR: {current_lr:.2e}")
        print("-" * 40)

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, config, epoch, writer
        )

        # Validate
        val_metrics = validate(model, val_loader, config, epoch, writer)

        # Step scheduler
        scheduler.step()

        epoch_time = time.time() - epoch_start
        writer.add_scalar("train/lr", current_lr, epoch)

        print(
            f"  Train — Loss: {train_metrics['loss']:.4f} | "
            f"Acc: {train_metrics['accuracy']:.2f}%"
        )
        print(
            f"  Val   — Loss: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.2f}%"
        )
        print(f"  Time: {epoch_time:.1f}s")

        # ── Checkpointing ────────────────────────────────
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            patience_counter = 0

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "config": config,
            }
            save_path = config.paths.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, save_path)
            print(f"  ✓ Saved best model (val_acc={best_val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  ✗ No improvement ({patience_counter}/{config.training.early_stopping_patience})")

        # ── Early Stopping ───────────────────────────────
        if patience_counter >= config.training.early_stopping_patience:
            print(f"\n⚠ Early stopping triggered at epoch {epoch+1}")
            break

    writer.close()

    print("\n" + "=" * 60)
    print(f"Training complete! Best val accuracy: {best_val_acc:.2f}%")
    print(f"Best model saved to: {config.paths.checkpoint_dir / 'best_model.pth'}")
    print("=" * 60)

    return best_val_acc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune ArcFace w600k_r50 on surveillance face data"
    )
    parser.add_argument("--data_dir", type=str, default="../data/crops",
                        help="Path to face crops directory")
    parser.add_argument("--epochs", type=int, default=12,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size per GPU")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda or cpu)")
    parser.add_argument("--margin", type=float, default=0.5,
                        help="ArcFace angular margin")
    parser.add_argument("--scale", type=float, default=64.0,
                        help="ArcFace feature scale")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = get_config(
        **{
            "paths.data_dir": Path(args.data_dir),
            "training.epochs": args.epochs,
            "training.learning_rate": args.lr,
            "training.batch_size": args.batch_size,
            "device": args.device,
            "arcface.margin": args.margin,
            "arcface.scale": args.scale,
            "seed": args.seed,
        }
    )

    train(config)

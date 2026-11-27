"""
Export fine-tuned ArcFace backbone for production inference.

Strips the ArcFace classification head and exports only the backbone
encoder that produces 512-dim L2-normalized embeddings. The exported
model replaces the pretrained weights used by the inference pipeline.

Supports export to:
- PyTorch (.pth) — state_dict only
- ONNX (.onnx) — for cross-framework deployment

Usage:
    python export_model.py --checkpoint checkpoints/best_model.pth --output ../ml/weights/
    python export_model.py --checkpoint checkpoints/best_model.pth --format onnx
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from config import get_config
from train import FineTuneModel, load_backbone


def export_pytorch(
    model: FineTuneModel,
    output_dir: Path,
    checkpoint_info: dict,
):
    """
    Export backbone weights as a PyTorch state_dict.

    Only saves the backbone parameters (no ArcFace head),
    making it drop-in compatible with the inference pipeline.
    """
    output_path = output_dir / "arcface_finetuned.pth"

    # Extract backbone-only state dict
    backbone_state = {
        k.replace("backbone.", ""): v
        for k, v in model.state_dict().items()
        if k.startswith("backbone.")
    }

    export_data = {
        "state_dict": backbone_state,
        "embedding_dim": 512,
        "architecture": "r50",
        "fine_tuned_from": "w600k_r50",
        "epochs_trained": checkpoint_info.get("epoch", "?"),
        "best_val_acc": checkpoint_info.get("best_val_acc", "?"),
    }

    torch.save(export_data, output_path)
    print(f"✓ Exported PyTorch backbone to: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")

    return output_path


def export_onnx(
    model: FineTuneModel,
    output_dir: Path,
):
    """
    Export backbone to ONNX format for cross-platform inference.

    Input:  [B, 3, 112, 112] — BGR face crops
    Output: [B, 512] — L2-normalized embeddings
    """
    output_path = output_dir / "arcface_finetuned.onnx"

    # Create a wrapper that only runs the backbone
    class BackboneWrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            emb = self.backbone(x)
            return nn.functional.normalize(emb, dim=1)

    wrapper = BackboneWrapper(model.backbone)
    wrapper.eval()

    dummy_input = torch.randn(1, 3, 112, 112).to(next(model.parameters()).device)

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "embedding": {0: "batch_size"},
        },
    )

    print(f"✓ Exported ONNX model to: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned ArcFace model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to training checkpoint (.pth)")
    parser.add_argument("--output", type=str, default="../ml/weights/",
                        help="Output directory for exported model")
    parser.add_argument("--format", type=str, choices=["pytorch", "onnx", "both"],
                        default="pytorch", help="Export format")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = get_config(device=args.device)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)

    # Rebuild model
    backbone = load_backbone(config)
    num_classes = checkpoint["model_state_dict"]["arcface_loss.arcface_head.weight"].shape[0]
    model = FineTuneModel(backbone, num_classes, config).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model from epoch {checkpoint.get('epoch', '?')}")
    print(f"Best val accuracy: {checkpoint.get('best_val_acc', '?')}%")
    print()

    if args.format in ("pytorch", "both"):
        export_pytorch(model, output_dir, checkpoint)

    if args.format in ("onnx", "both"):
        export_onnx(model, output_dir)

    print("\n✓ Export complete!")


if __name__ == "__main__":
    main()

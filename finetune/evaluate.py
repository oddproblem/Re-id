"""
Evaluation script for fine-tuned ArcFace model.

Computes standard face recognition metrics:
- Top-1 and Top-5 accuracy
- Rank-1 identification rate
- Cosine similarity distributions (genuine vs impostor)

Usage:
    python evaluate.py --model_path checkpoints/best_model.pth
    python evaluate.py --model_path checkpoints/best_model.pth --data_dir ../data/crops
"""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from tqdm import tqdm

from config import get_config, Config
from dataset import create_dataloaders, FaceCropDataset, build_transforms
from train import FineTuneModel, load_backbone


@torch.no_grad()
def extract_all_embeddings(
    model: FineTuneModel,
    dataloader,
    device: str,
) -> tuple:
    """
    Extract embeddings and labels for the entire dataset.

    Returns:
        embeddings: np.ndarray [N, 512]
        labels:     np.ndarray [N]
    """
    model.eval()
    all_embeddings = []
    all_labels = []

    for images, labels in tqdm(dataloader, desc="Extracting embeddings"):
        images = images.to(device)
        with autocast():
            embeddings = model.extract_embeddings(images)
        embeddings = F.normalize(embeddings, dim=1)

        all_embeddings.append(embeddings.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_embeddings), np.concatenate(all_labels)


def compute_accuracy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    k_values: list = [1, 5],
) -> dict:
    """
    Compute Top-K identification accuracy using nearest-neighbor search.

    For each query embedding, finds the K closest embeddings (excluding self)
    and checks if the correct label appears in the top-K.
    """
    # Compute full cosine similarity matrix
    similarity = embeddings @ embeddings.T  # [N, N]
    np.fill_diagonal(similarity, -1.0)  # Exclude self-matches

    results = {}
    for k in k_values:
        top_k_indices = np.argsort(similarity, axis=1)[:, -k:]  # Top-K indices
        top_k_labels = labels[top_k_indices]

        correct = np.any(top_k_labels == labels[:, None], axis=1)
        acc = 100.0 * np.mean(correct)
        results[f"top{k}_accuracy"] = acc

    return results


def compute_similarity_stats(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """
    Compute genuine and impostor similarity distributions.

    Genuine pairs: same identity
    Impostor pairs: different identities
    """
    similarity = embeddings @ embeddings.T
    n = len(labels)

    genuine_scores = []
    impostor_scores = []

    for i in range(n):
        for j in range(i + 1, min(i + 100, n)):  # Sample to avoid O(n²)
            if labels[i] == labels[j]:
                genuine_scores.append(similarity[i, j])
            else:
                impostor_scores.append(similarity[i, j])

    genuine = np.array(genuine_scores) if genuine_scores else np.array([0.0])
    impostor = np.array(impostor_scores) if impostor_scores else np.array([0.0])

    return {
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
        "separability": float(np.mean(genuine) - np.mean(impostor)),
    }


def evaluate(config: Config, model_path: str):
    """
    Full evaluation pipeline.

    Loads the fine-tuned model, extracts embeddings from the validation set,
    and computes identification metrics.
    """
    print("=" * 60)
    print("ArcFace Fine-Tuned Model Evaluation")
    print("=" * 60)

    # Load data
    _, val_loader, num_classes = create_dataloaders(config)

    # Load model
    backbone = load_backbone(config)
    model = FineTuneModel(backbone, num_classes, config).to(config.device)

    checkpoint = torch.load(model_path, map_location=config.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch = checkpoint.get("epoch", "?")
    best_val_acc = checkpoint.get("best_val_acc", "?")

    print(f"\nLoaded checkpoint from epoch {best_epoch}")
    print(f"Checkpoint val accuracy: {best_val_acc}%")
    print()

    # Extract embeddings
    embeddings, labels = extract_all_embeddings(model, val_loader, config.device)
    print(f"Extracted {len(embeddings)} embeddings ({num_classes} classes)")

    # Compute metrics
    accuracy = compute_accuracy(embeddings, labels, k_values=[1, 5])
    similarity = compute_similarity_stats(embeddings, labels)

    # Report
    print("\n" + "-" * 40)
    print("Identification Metrics")
    print("-" * 40)
    print(f"  Rank-1 (Top-1) Accuracy: {accuracy['top1_accuracy']:.2f}%")
    print(f"  Top-5 Accuracy:          {accuracy['top5_accuracy']:.2f}%")

    print("\n" + "-" * 40)
    print("Similarity Analysis")
    print("-" * 40)
    print(f"  Genuine mean ± std:  {similarity['genuine_mean']:.4f} ± {similarity['genuine_std']:.4f}")
    print(f"  Impostor mean ± std: {similarity['impostor_mean']:.4f} ± {similarity['impostor_std']:.4f}")
    print(f"  Separability gap:    {similarity['separability']:.4f}")

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)

    return {**accuracy, **similarity}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned ArcFace model")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to saved model checkpoint")
    parser.add_argument("--data_dir", type=str, default="../data/crops",
                        help="Path to face crops directory")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda or cpu)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = get_config(**{"paths.data_dir": Path(args.data_dir), "device": args.device})
    evaluate(config, args.model_path)

"""
ArcFace (Additive Angular Margin) Loss Head.

Implements the ArcFace classification head from:
    "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
    Deng et al., CVPR 2019

The head takes L2-normalized embeddings and applies an additive angular
margin penalty to the target logit before softmax, encouraging inter-class
separability in the angular (cosine) space.

Formula:
    L = -log( e^(s * cos(θ_yi + m)) / (e^(s * cos(θ_yi + m)) + Σ_{j≠yi} e^(s * cos(θ_j))) )

Where:
    s = feature scale (default 64)
    m = angular margin (default 0.5 radians ≈ 28.6°)
    θ = angle between feature and weight vectors
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """
    ArcFace angular margin classification head.

    Args:
        embedding_dim: Dimensionality of input embeddings (512)
        num_classes:   Number of identity classes
        margin:        Additive angular margin in radians (default: 0.5)
        scale:         Feature re-scaling factor (default: 64.0)
        easy_margin:   Use the easy margin formulation (default: False)
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = 100,
        margin: float = 0.5,
        scale: float = 64.0,
        easy_margin: bool = False,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        self.easy_margin = easy_margin

        # Learnable class-center weights (normalized during forward)
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        # Precompute margin terms
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute ArcFace logits.

        Args:
            embeddings: L2-normalized face embeddings [B, embedding_dim]
            labels:     Ground truth class labels [B]

        Returns:
            Scaled logits with angular margin applied [B, num_classes]
        """
        # Normalize weights
        normalized_weight = F.normalize(self.weight, dim=1)

        # Compute cosine similarity: cos(θ) = x · W^T
        cosine = F.linear(F.normalize(embeddings), normalized_weight)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)  # Numerical stability

        # Compute sin(θ) from cos(θ)
        sine = torch.sqrt(1.0 - cosine.pow(2))

        # cos(θ + m) = cos(θ)cos(m) - sin(θ)sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.threshold, phi, cosine - self.mm)

        # Create one-hot mask for target class
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        # Apply margin only to the target class logit
        logits = one_hot * phi + (1.0 - one_hot) * cosine

        # Re-scale
        logits *= self.scale

        return logits


class ArcFaceLoss(nn.Module):
    """
    Combined ArcFace head + CrossEntropy loss.

    This module wraps ArcFaceHead and computes the final classification
    loss in a single forward pass.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = 100,
        margin: float = 0.5,
        scale: float = 64.0,
        easy_margin: bool = False,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.arcface_head = ArcFaceHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            margin=margin,
            scale=scale,
            easy_margin=easy_margin,
        )
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple:
        """
        Args:
            embeddings: [B, embedding_dim] face embeddings
            labels:     [B] identity labels

        Returns:
            loss:   Scalar ArcFace + CE loss
            logits: [B, num_classes] scaled logits (for accuracy computation)
        """
        logits = self.arcface_head(embeddings, labels)
        loss = self.criterion(logits, labels)
        return loss, logits

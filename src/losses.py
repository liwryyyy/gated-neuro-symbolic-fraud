"""Imbalanced-learning loss functions operating on real data (no synthetic oversampling)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossWithLogits(nn.Module):
    """
    Binary Focal Loss operating directly on raw logits for numerical stability.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Designed for extreme class imbalance (~0.17% fraud) without generating synthetic samples.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1)
        targets = targets.view(-1).float()

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        modulating = (1.0 - p_t).clamp(min=1e-6).pow(self.gamma)

        loss = alpha_t * modulating * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedBCEWithLogits(nn.Module):
    """Cost-sensitive weighted BCE loss with capped positive class weight."""

    def __init__(self, pos_weight: float = 25.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits.view(-1), targets.view(-1).float(), pos_weight=self.pos_weight
        )

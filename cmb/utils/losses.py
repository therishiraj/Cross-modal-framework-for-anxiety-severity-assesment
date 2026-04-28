"""
Loss Functions
===============
Implements the training objectives defined in Eq. (17) of the paper:

    L = -Σ y_i log(ŷ_i)        [classification — cross-entropy]
    L = (1/N) Σ (y_i - ŷ_i)²  [regression — MSE]

Also provides a combined utility-loss formulation (TWD-UL) used
in the ablation study (Section 6.1) with parameter δ ∈ [0, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnxietySeverityLoss(nn.Module):
    """
    Unified loss for anxiety severity assessment.

    Args:
        task (str): 'classification' or 'regression'.
        label_smoothing (float): Label smoothing for classification.
            Default: 0.0
    """

    def __init__(self, task: str = "classification", label_smoothing: float = 0.0):
        super().__init__()
        assert task in ("classification", "regression")
        self.task = task

        if task == "classification":
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        else:
            self.loss_fn = nn.MSELoss()

    def forward(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            predictions (Tensor):
                Classification → (B, num_classes) logits.
                Regression     → (B, 1) or (B,) values.
            targets (Tensor):
                Classification → (B,) long integer class indices.
                Regression     → (B,) float severity scores.

        Returns:
            Tensor: Scalar loss value.
        """
        if self.task == "regression":
            predictions = predictions.squeeze(-1).float()
            targets = targets.float()
        return self.loss_fn(predictions, targets)


class TWDLoss(nn.Module):
    """
    Three-way decision (TWD) combined utility-loss function used in
    the ablation study (Section 6.1).

    Balances classification loss (δ=0) against utility-based optimization
    (δ=1) via a trade-off parameter δ ∈ [0, 1].

    Args:
        delta (float): Trade-off between utility and loss components.
            δ=0 → pure loss (TWD-L),
            δ=1 → pure utility (TWD-U),
            δ=0.4 → balanced (TWD-UL, default from paper).
        alpha (float): Error weighting in CER formula. Default: 0.8.
    """

    def __init__(self, delta: float = 0.4, alpha: float = 0.8):
        super().__init__()
        assert 0.0 <= delta <= 1.0, "delta must be in [0, 1]"
        self.delta = delta
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        confidence: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            predictions (Tensor): (B, num_classes) logits.
            targets (Tensor): (B,) ground-truth class indices.
            confidence (Tensor, optional): (B, num_classes) softmax probs.
                If None, computed from predictions.

        Returns:
            Tensor: Scalar loss.
        """
        loss_component = self.ce_loss(predictions, targets)

        if self.delta == 0.0:
            return loss_component  # TWD-L

        if confidence is None:
            confidence = F.softmax(predictions, dim=-1)

        # Utility component: maximize confidence of correct class
        correct_conf = confidence[torch.arange(len(targets)), targets]
        utility_component = (1.0 - correct_conf).mean()

        return (1 - self.delta) * loss_component + self.delta * utility_component

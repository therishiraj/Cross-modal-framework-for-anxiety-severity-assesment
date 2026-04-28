"""
Cross-Modal Concept Binding (CMB) Model
========================================
Main model class implementing the CMB framework for accessible
multimodal anxiety severity assessment.

Reference:
    Rishi Raj et al., "Cross-Modal Concept Binding for Accessible
    Multimodal Anxiety Severity Assessment", NIT Calicut.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders.text_encoder import TextEncoder
from .encoders.audio_encoder import AudioEncoder
from .encoders.visual_encoder import VisualEncoder
from .fusion.cross_modal_attention import CrossModalAttention
from .fusion.concept_binding import ConceptBindingModule


class CMBModel(nn.Module):
    """
    Cross-Modal Concept Binding (CMB) framework for multimodal
    anxiety severity assessment.

    The model processes text, audio, and visual modalities through
    dedicated encoders, applies cross-modal attention-based concept
    binding, and produces a severity prediction.

    Args:
        text_model_name (str): HuggingFace model name for text encoder.
            Default: 'distilbert-base-uncased'
        audio_input_dim (int): Dimension of input audio features (e.g. MFCC).
            Default: 40
        visual_input_dim (int): Dimension of input visual features.
            Default: 512
        embed_dim (int): Common embedding dimension d for all modalities.
            Default: 256
        num_heads (int): Number of attention heads in cross-modal attention.
            Default: 4
        num_classes (int): Number of output classes. Set to 1 for regression.
            Default: 3
        task (str): 'classification' or 'regression'.
            Default: 'classification'
        modality_dropout_p (float): Probability of dropping a modality during
            training for robustness. Default: 0.2
        dropout (float): General dropout rate. Default: 0.1
    """

    def __init__(
        self,
        text_model_name: str = "distilbert-base-uncased",
        audio_input_dim: int = 40,
        visual_input_dim: int = 512,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_classes: int = 3,
        task: str = "classification",
        modality_dropout_p: float = 0.2,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert task in ("classification", "regression"), (
            "task must be 'classification' or 'regression'"
        )

        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.task = task
        self.modality_dropout_p = modality_dropout_p

        # ── Unimodal Encoders ──────────────────────────────────────────────
        self.text_encoder = TextEncoder(
            model_name=text_model_name, output_dim=embed_dim
        )
        self.audio_encoder = AudioEncoder(
            input_dim=audio_input_dim, hidden_dim=128, output_dim=embed_dim
        )
        self.visual_encoder = VisualEncoder(
            input_dim=visual_input_dim, hidden_dim=128, output_dim=embed_dim
        )

        # ── Cross-Modal Concept Binding ────────────────────────────────────
        self.cmb_module = ConceptBindingModule(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # ── Severity Head ──────────────────────────────────────────────────
        # Input to MLP is 3 * embed_dim (concatenated Z^T, Z^A, Z^V after pooling)
        mlp_input_dim = embed_dim * 3
        self.severity_head = nn.Sequential(
            nn.Linear(mlp_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes if task == "classification" else 1),
        )

    # ── Forward Pass ──────────────────────────────────────────────────────────

    def forward(
        self,
        text_input: dict,
        audio_input: torch.Tensor,
        visual_input: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass of the CMB framework.

        Args:
            text_input (dict): Tokenized text input with keys
                'input_ids' and 'attention_mask'.
            audio_input (Tensor): Shape (B, L_A, audio_input_dim).
            visual_input (Tensor): Shape (B, L_V, visual_input_dim).

        Returns:
            Tensor: Logits of shape (B, num_classes) for classification,
                    or (B, 1) for regression.
        """
        # Step 1: Unimodal Feature Extraction
        H_T = self.text_encoder(text_input)    # (B, L_T, d)
        H_A = self.audio_encoder(audio_input)  # (B, L_A, d)
        H_V = self.visual_encoder(visual_input)  # (B, L_V, d)

        # Step 2: Stochastic Modality Dropout (training only)
        if self.training:
            H_T, H_A, H_V = self._modality_dropout(H_T, H_A, H_V)

        # Step 3: Cross-Modal Concept Binding → H^CMB = [Z^T; Z^A; Z^V]
        H_CMB = self.cmb_module(H_T, H_A, H_V)  # (B, L_T+L_A+L_V, d)

        # Step 4: Temporal Mean Pooling
        h = H_CMB.mean(dim=1)  # (B, 3*d) after CMB stacks and pools

        # Step 5: Severity Prediction
        logits = self.severity_head(h)  # (B, num_classes) or (B, 1)

        return logits

    def _modality_dropout(
        self,
        H_T: torch.Tensor,
        H_A: torch.Tensor,
        H_V: torch.Tensor,
    ):
        """
        Stochastic modality dropout as described in Eq. (18) of the paper.
        Each modality is independently masked with probability p.
        At least one modality is always kept active.
        """
        device = H_T.device
        masks = torch.bernoulli(
            torch.full((3,), 1 - self.modality_dropout_p)
        ).to(device)

        # Ensure at least one modality is active
        if masks.sum() == 0:
            masks[torch.randint(0, 3, (1,)).item()] = 1.0

        H_T = H_T * masks[0]
        H_A = H_A * masks[1]
        H_V = H_V * masks[2]
        return H_T, H_A, H_V

    def predict(
        self,
        text_input: dict,
        audio_input: torch.Tensor,
        visual_input: torch.Tensor,
    ) -> dict:
        """
        Inference method returning predictions and confidence scores.

        Returns:
            dict with keys:
                'logits'      – raw output tensor
                'predictions' – class indices (classification) or values
                'confidence'  – softmax probabilities (classification only)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(text_input, audio_input, visual_input)

        result = {"logits": logits}

        if self.task == "classification":
            probs = F.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)
            result["predictions"] = preds
            result["confidence"] = probs
        else:
            result["predictions"] = logits.squeeze(-1)

        return result

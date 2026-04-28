"""
Concept Binding Module
=======================
Implements Eqs. (11)-(14) from the paper:

    Z^T = CMA(H^T, H^A) + CMA(H^T, H^V)          [Eq. 11]
    Z^A = CMA(H^A, H^T) + CMA(H^A, H^V)          [Eq. 12]
    Z^V = CMA(H^V, H^T) + CMA(H^V, H^A)          [Eq. 13]
    H^CMB = [Z^T ; Z^A ; Z^V]                      [Eq. 14]

Each modality queries both other modalities via cross-modal attention,
then all enhanced representations are concatenated to form the
concept binding space H^CMB.
"""

import torch
import torch.nn as nn

from .cross_modal_attention import MultiHeadCrossModalAttention


class ConceptBindingModule(nn.Module):
    """
    Constructs the Cross-Modal Concept Binding (CMB) representation.

    For each modality, this module:
        1. Attends to both other modalities via multi-head CMA.
        2. Adds the attended context to the original via residual connection.
        3. Applies layer norm for stable training.
        4. Concatenates all three enhanced representations.
        5. Applies temporal mean pooling to produce a fixed-size vector.

    Args:
        embed_dim (int): Embedding dimension shared across modalities.
        num_heads (int): Number of attention heads.
        dropout (float): Dropout rate.
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim

        # ── Text queries Audio and Visual ──────────────────────────────────
        self.cma_T_from_A = MultiHeadCrossModalAttention(embed_dim, num_heads, dropout)
        self.cma_T_from_V = MultiHeadCrossModalAttention(embed_dim, num_heads, dropout)

        # ── Audio queries Text and Visual ──────────────────────────────────
        self.cma_A_from_T = MultiHeadCrossModalAttention(embed_dim, num_heads, dropout)
        self.cma_A_from_V = MultiHeadCrossModalAttention(embed_dim, num_heads, dropout)

        # ── Visual queries Text and Audio ──────────────────────────────────
        self.cma_V_from_T = MultiHeadCrossModalAttention(embed_dim, num_heads, dropout)
        self.cma_V_from_A = MultiHeadCrossModalAttention(embed_dim, num_heads, dropout)

        # ── Layer Normalization (post-residual) ────────────────────────────
        self.norm_T = nn.LayerNorm(embed_dim)
        self.norm_A = nn.LayerNorm(embed_dim)
        self.norm_V = nn.LayerNorm(embed_dim)

        # ── Final projection over concatenated 3*embed_dim space ───────────
        self.output_proj = nn.Linear(embed_dim * 3, embed_dim * 3)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        H_T: torch.Tensor,
        H_A: torch.Tensor,
        H_V: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute H^CMB from unimodal representations.

        Args:
            H_T (Tensor): Text features.   Shape (B, L_T, d).
            H_A (Tensor): Audio features.  Shape (B, L_A, d).
            H_V (Tensor): Visual features. Shape (B, L_V, d).

        Returns:
            Tensor: Pooled concept binding vector. Shape (B, 3*d).
        """
        # ── Eq. (11): Enhanced text via audio and visual ───────────────────
        Z_T = H_T + self.cma_T_from_A(H_T, H_A) + self.cma_T_from_V(H_T, H_V)
        Z_T = self.norm_T(Z_T)  # (B, L_T, d)

        # ── Eq. (12): Enhanced audio via text and visual ───────────────────
        Z_A = H_A + self.cma_A_from_T(H_A, H_T) + self.cma_A_from_V(H_A, H_V)
        Z_A = self.norm_A(Z_A)  # (B, L_A, d)

        # ── Eq. (13): Enhanced visual via text and audio ───────────────────
        Z_V = H_V + self.cma_V_from_T(H_V, H_T) + self.cma_V_from_A(H_V, H_A)
        Z_V = self.norm_V(Z_V)  # (B, L_V, d)

        # ── Eq. (15): Temporal mean pooling per modality ───────────────────
        z_T = Z_T.mean(dim=1)  # (B, d)
        z_A = Z_A.mean(dim=1)  # (B, d)
        z_V = Z_V.mean(dim=1)  # (B, d)

        # ── Eq. (14): Concept binding via concatenation ────────────────────
        H_CMB = torch.cat([z_T, z_A, z_V], dim=-1)  # (B, 3*d)
        H_CMB = self.dropout(self.output_proj(H_CMB))

        return H_CMB

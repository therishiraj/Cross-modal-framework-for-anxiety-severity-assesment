"""
Cross-Modal Attention (CMA)
============================
Implements the cross-modal attention operation defined in Definition 8 / Eq. (10):

    CMA(H^m1, H^m2) = softmax( (H^m1 W^Q)(H^m2 W^K)^T / sqrt(d) ) (H^m2 W^V)

where the query comes from modality m1 and keys/values from modality m2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossModalAttention(nn.Module):
    """
    Scaled dot-product cross-modal attention (single head).

    Args:
        embed_dim (int): Embedding dimension d.
        dropout (float): Attention dropout rate.
    """

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = math.sqrt(embed_dim)

        self.W_Q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)

        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        H_m1: torch.Tensor,
        H_m2: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute CMA(H_m1, H_m2).

        Args:
            H_m1 (Tensor): Query modality. Shape (B, L_m1, d).
            H_m2 (Tensor): Key/Value modality. Shape (B, L_m2, d).
            key_padding_mask (BoolTensor, optional): Shape (B, L_m2).
                True positions are masked out (ignored).

        Returns:
            Tensor: Cross-attended representation. Shape (B, L_m1, d).
        """
        Q = self.W_Q(H_m1)  # (B, L_m1, d)
        K = self.W_K(H_m2)  # (B, L_m2, d)
        V = self.W_V(H_m2)  # (B, L_m2, d)

        # Scaled dot-product similarity: (B, L_m1, L_m2)
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale

        if key_padding_mask is not None:
            # Expand mask: (B, 1, L_m2)
            mask = key_padding_mask.unsqueeze(1)
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)  # (B, L_m1, L_m2)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values: (B, L_m1, d)
        out = torch.bmm(attn_weights, V)
        return out


class MultiHeadCrossModalAttention(nn.Module):
    """
    Multi-head version of CrossModalAttention, as in Definition 4 / Eq. (5-6).

    Args:
        embed_dim (int): Total embedding dimension.
        num_heads (int): Number of attention heads H.
        dropout (float): Dropout rate.
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Project Q, K, V for all heads at once
        self.W_Q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_O = nn.Linear(embed_dim, embed_dim, bias=False)

        self.scale = math.sqrt(self.head_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d) → (B, H, L, d/H)"""
        B, L, d = x.shape
        x = x.view(B, L, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)  # (B, H, L, head_dim)

    def forward(
        self,
        H_m1: torch.Tensor,
        H_m2: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            H_m1 (Tensor): (B, L_m1, d) — query modality.
            H_m2 (Tensor): (B, L_m2, d) — key/value modality.
            key_padding_mask (BoolTensor, optional): (B, L_m2).

        Returns:
            Tensor: (B, L_m1, d)
        """
        B = H_m1.size(0)

        Q = self._split_heads(self.W_Q(H_m1))  # (B, H, L_m1, hd)
        K = self._split_heads(self.W_K(H_m2))  # (B, H, L_m2, hd)
        V = self._split_heads(self.W_V(H_m2))  # (B, H, L_m2, hd)

        # Attention scores: (B, H, L_m1, L_m2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if key_padding_mask is not None:
            # (B, 1, 1, L_m2)
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Context: (B, H, L_m1, hd)
        context = torch.matmul(attn_weights, V)

        # Merge heads: (B, L_m1, d)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(B, -1, self.embed_dim)

        return self.W_O(context)

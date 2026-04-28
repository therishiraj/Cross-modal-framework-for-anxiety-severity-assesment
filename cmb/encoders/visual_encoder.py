"""
Visual Encoder (Inception-LSTM)
================================
Processes per-frame facial features (e.g. OpenFace AUs or Inception
embeddings) over a temporal sequence.

Architecture:
    Frame-level MLP (mimics Inception feature extraction if raw CNN
    features are provided) → BiLSTM (temporal modelling) →
    Linear projection → (B, L_V, d)

Note:
    If using pre-extracted Inception features (e.g. from InceptionV3),
    set input_dim to the feature vector size (e.g. 2048 for InceptionV3
    pool layer, or 49 for OpenFace AU features).
"""

import torch
import torch.nn as nn


class VisualEncoder(nn.Module):
    """
    Inception-LSTM visual encoder for facial feature sequences.

    Args:
        input_dim (int): Dimension of per-frame visual features.
            Default: 512 (compatible with OpenFace + PCA or Inception)
        hidden_dim (int): LSTM hidden size. Default: 128
        output_dim (int): Shared embedding dimension d. Default: 256
        num_lstm_layers (int): LSTM depth. Default: 2
        dropout (float): Dropout between LSTM layers. Default: 0.1
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Frame-level feature transformation (Inception-style MLP block)
        self.frame_encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
        )

        # Temporal modelling across frames
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0,
            bidirectional=True,
        )

        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): Per-frame visual features. Shape (B, L_V, input_dim).

        Returns:
            Tensor: Visual representation. Shape (B, L_V, output_dim).
        """
        x = self.frame_encoder(x)   # (B, L_V, 128)
        x, _ = self.lstm(x)         # (B, L_V, 2*hidden_dim)
        return self.projection(x)   # (B, L_V, output_dim)

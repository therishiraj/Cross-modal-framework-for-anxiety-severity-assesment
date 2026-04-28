"""
Audio Encoder (CNN-LSTM)
=========================
Processes MFCC or other acoustic feature sequences.

Architecture: 1D CNN (local pattern extraction) → LSTM (temporal
modelling) → Linear projection → (B, L_A, d)
"""

import torch
import torch.nn as nn


class AudioEncoder(nn.Module):
    """
    CNN-LSTM audio encoder for MFCC feature sequences.

    Args:
        input_dim (int): Number of MFCC coefficients (feature dim).
            Default: 40
        hidden_dim (int): LSTM hidden state size. Default: 128
        output_dim (int): Shared embedding dimension d. Default: 256
        num_lstm_layers (int): Number of LSTM layers. Default: 2
        dropout (float): Dropout between LSTM layers. Default: 0.1
    """

    def __init__(
        self,
        input_dim: int = 40,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Local temporal pattern extraction via 1D convolutions
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
        )

        # Bidirectional LSTM for long-range temporal dependencies
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0,
            bidirectional=True,
        )

        # Project biLSTM output (2 * hidden_dim) to shared dim
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): MFCC features. Shape (B, L_A, input_dim).

        Returns:
            Tensor: Audio representation. Shape (B, L_A, output_dim).
        """
        # CNN expects (B, C, L) → transpose
        x = x.permute(0, 2, 1)          # (B, input_dim, L_A)
        x = self.cnn(x)                  # (B, 128, L_A)
        x = x.permute(0, 2, 1)          # (B, L_A, 128)

        x, _ = self.lstm(x)              # (B, L_A, 2*hidden_dim)
        return self.projection(x)        # (B, L_A, output_dim)

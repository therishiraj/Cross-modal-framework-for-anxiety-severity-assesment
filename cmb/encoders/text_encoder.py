"""
Text Encoder
=============
Wraps DistilBERT (or any HuggingFace transformer) and projects the
token-level hidden states to the shared embedding dimension d.

Architecture: DistilBERT → Linear projection → (B, L_T, d)
"""

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """
    Text encoder based on DistilBERT.

    Args:
        model_name (str): HuggingFace model name.
            Default: 'distilbert-base-uncased'
        output_dim (int): Target embedding dimension d. Default: 256
        freeze_base (bool): If True, freeze transformer weights and only
            train the projection layer. Default: False
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        output_dim: int = 256,
        freeze_base: bool = False,
    ):
        super().__init__()
        try:
            from transformers import AutoModel
            self.transformer = AutoModel.from_pretrained(model_name)
            self.hidden_size = self.transformer.config.hidden_size
        except ImportError:
            raise ImportError(
                "transformers package is required. "
                "Install with: pip install transformers"
            )

        if freeze_base:
            for param in self.transformer.parameters():
                param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, text_input: dict) -> torch.Tensor:
        """
        Args:
            text_input (dict): Must contain:
                - 'input_ids'      : (B, L_T)
                - 'attention_mask' : (B, L_T)

        Returns:
            Tensor: Token-level features. Shape (B, L_T, output_dim).
        """
        outputs = self.transformer(
            input_ids=text_input["input_ids"],
            attention_mask=text_input.get("attention_mask"),
        )
        # last_hidden_state: (B, L_T, hidden_size)
        hidden = outputs.last_hidden_state
        return self.projection(hidden)  # (B, L_T, output_dim)

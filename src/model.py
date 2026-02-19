"""
Transformer Classifier Model
Architectural Trade-offs in Transformer Models: A Controlled Grid Search and Complexity Analysis
"""

import math
import torch
import torch.nn as nn


class TransformerClassifier(nn.Module):
    """
    A Transformer-based text classifier for binary sentiment analysis.

    Architecture:
        - Token embedding + learned positional encoding
        - N-layer Transformer encoder (multi-head self-attention + FFN)
        - Masked global average pooling
        - 2-layer MLP classification head
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_heads: int,
        seq_length: int,
        num_classes: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        self.num_layers = num_layers

        # Embedding + positional encoding
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(seq_length, hidden_dim))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_mask = (x == 0)

        embedded = self.embedding(x) + self.pos_encoding[: x.size(1)]
        encoded = self.transformer(embedded, src_key_padding_mask=pad_mask)

        # Adjust mask if sequence was truncated internally
        actual_seq_len = encoded.size(1)
        if pad_mask.size(1) != actual_seq_len:
            pad_mask = pad_mask[:, :actual_seq_len]

        # Masked global average pooling
        mask = (~pad_mask).float().unsqueeze(-1)
        mask_sum = torch.clamp(mask.sum(dim=1), min=1e-8)
        pooled = (encoded * mask).sum(dim=1) / mask_sum

        return self.classifier(pooled)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_parameter_norms(self) -> dict:
        """
        Compute L2, Frobenius, per-layer, and spectral norms.
        Used for generalization bound analysis.
        """
        total_sq = 0.0
        layer_norms = {}

        for name, param in self.named_parameters():
            if param.requires_grad:
                norm = param.data.norm(2).item()
                layer_norms[name] = norm
                total_sq += norm ** 2

        l2_norm = math.sqrt(total_sq)

        spectral_norms = {}
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                _, S, _ = torch.svd(module.weight.data)
                spectral_norms[name] = S[0].item()

        frobenius_norm = math.sqrt(
            sum(p.norm("fro").item() ** 2 for p in self.parameters())
        )

        return {
            "l2_norm": l2_norm,
            "frobenius_norm": frobenius_norm,
            "layer_norms": layer_norms,
            "spectral_norms": spectral_norms,
        }

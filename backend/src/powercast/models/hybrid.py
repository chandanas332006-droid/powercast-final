"""Genuine Hybrid GRU-Transformer forecaster combining recurrent state encoding with causal self-attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import SinusoidalPositionalEncoding


class HybridGRUTransformerForecaster(nn.Module):
    """
    Sequential Hybrid GRU-Transformer architecture:
      1. GRU encodes step-by-step local inductive bias across the input window.
      2. Linear projection + positional encoding maps GRU hidden trajectory to d_model.
      3. Causal TransformerEncoder attends across the entire GRU state sequence.
      4. Gated residual fusion merges final GRU state and final Transformer attention state.
    """

    def __init__(
        self,
        input_dim: int,
        gru_hidden_size: int = 64,
        gru_layers: int = 1,
        d_model: int = 64,
        nhead: int = 4,
        transformer_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        forecast_horizon: int = 1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")

        gru_dropout = dropout if gru_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.gru_to_model = (
            nn.Identity()
            if gru_hidden_size == d_model
            else nn.Linear(gru_hidden_size, d_model)
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        # Residual fusion gate between recurrent last state and attention context
        self.fusion_gate = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_seq, _ = self.gru(x)
        projected = self.gru_to_model(gru_seq)
        attn_in = self.drop(self.pos_enc(projected))
        seq_len = attn_in.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=attn_in.device)
        attn_out = self.transformer(attn_in, mask=causal_mask, is_causal=True)

        rec_last = projected[:, -1, :]
        att_last = attn_out[:, -1, :]
        gate = torch.sigmoid(self.fusion_gate(torch.cat([rec_last, att_last], dim=-1)))
        fused = self.norm(gate * att_last + (1.0 - gate) * rec_last)
        return self.head(fused)

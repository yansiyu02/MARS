"""Temporal encoder for time series selection embedding.

Implements a TimesNet-inspired temporal encoder that processes raw time series
and produces a fixed-dimensional embedding.

Architecture:
- 1D convolution stem for local pattern extraction
- Multiple TimesNet blocks (2D convolution over period-folded time series)
- Global average pooling + projection head

Reference: TimesNet (ICLR 2023) - we use a simplified version suitable
for the selection embedding task (single series, classification-style embedding).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# TimesBlock - core 2D convolution block over period-folded representation
# ---------------------------------------------------------------------------

class TimesBlock(nn.Module):
    """TimesNet block with 2D convolution on period-folded time series.

    Folds the 1D time series into a 2D (period x segments) grid and applies
    2D convolutions to capture both intra-period and inter-period patterns.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        top_k: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.d_model = d_model

        # 2D convolution layers for each period component
        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d_model, d_ff, kernel_size=(3, 3), padding=(1, 1)),
                nn.GELU(),
                nn.Conv2d(d_ff, d_model, kernel_size=(3, 3), padding=(1, 1)),
                nn.Dropout(dropout),
            )
            for _ in range(top_k)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, period_list: list[int]) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, T, d_model) - input time series features.
        period_list : list[int]
            List of top-k period lengths to use for 2D folding.

        Returns
        -------
        torch.Tensor
            Shape (B, T, d_model) - output features.
        """
        B, T, D = x.shape
        residual = x

        # Process each period component and sum
        output = torch.zeros_like(x)
        for i, period in enumerate(period_list[:self.top_k]):
            if period < 2:
                period = 2
            # Fold: (B, T, D) -> (B, period, ceil(T/period), D)
            n_segments = math.ceil(T / period)
            # Pad to multiple of period
            pad_len = n_segments * period - T
            if pad_len > 0:
                x_padded = F.pad(x, (0, 0, 0, pad_len))
            else:
                x_padded = x

            # Reshape to 2D grid: (B, D, period, n_segments)
            x_2d = rearrange(x_padded, "b (p s) d -> b d p s", p=period, s=n_segments)

            # Apply 2D conv
            x_2d = self.conv_layers[i](x_2d)

            # Unfold back: (B, D, period, n_segments) -> (B, T, D)
            x_out = rearrange(x_2d, "b d p s -> b (p s) d")
            if pad_len > 0:
                x_out = x_out[:, :T, :]

            output = output + x_out / self.top_k

        output = self.norm(residual + self.dropout(output))
        return output


# ---------------------------------------------------------------------------
# Period detection (FFT-based)
# ---------------------------------------------------------------------------

def detect_top_k_periods(x: torch.Tensor, top_k: int = 3) -> list[int]:
    """Detect top-k periods from time series using FFT.

    Parameters
    ----------
    x : torch.Tensor
        Shape (B, T) or (B, 1, T) - raw time series.
    top_k : int
        Number of top periods to return.

    Returns
    -------
    list[int]
        Top-k period lengths.
    """
    if x.dim() == 3:
        x = x.squeeze(1)  # (B, T)

    B, T = x.shape
    # Use first sample's FFT for simplicity (or average over batch)
    # For batch processing, we use the median period pattern
    x_np = x.detach().cpu().float()

    periods_batch = []
    for b in range(min(B, 4)):  # sample up to 4 from batch
        ts = x_np[b]
        n = len(ts)
        fft_vals = torch.fft.rfft(ts - ts.mean())
        power = torch.abs(fft_vals) ** 2
        # Skip DC component (index 0)
        power[0] = 0
        # Get top-k frequencies
        top_freqs = torch.topk(power, min(top_k * 2, len(power) - 1)).indices
        for freq_idx in top_freqs:
            if freq_idx > 0:
                period = max(2, int(n / freq_idx.item()))
                periods_batch.append(period)

    # Return most common periods, limited to top_k
    from collections import Counter
    counter = Counter(periods_batch)
    top_periods = [p for p, _ in counter.most_common(top_k)]
    if not top_periods:
        top_periods = [24, 12, 6]  # default
    return top_periods[:top_k]


# ---------------------------------------------------------------------------
# Temporal Encoder
# ---------------------------------------------------------------------------

class TemporalEncoder(nn.Module):
    """TimesNet-based temporal encoder for time series.

    Takes raw 1D time series and produces a d_model-dimensional embedding.

    Architecture:
    1. 1D conv stem (patchify-style) to project to d_model channels
    2. N TimesNet blocks with 2D convolutions
    3. Global average pooling over time dimension
    4. Projection head to embedding_dim
    """

    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 128,
        d_ff: int = 256,
        num_layers: int = 4,
        top_k: int = 3,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 1024,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        self.top_k = top_k

        # Patch embedding stem: 1D conv with stride = patch_size
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model // 2, kernel_size=patch_size * 2,
                      stride=patch_size, padding=patch_size // 2),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1),
        )

        # Compute reduced sequence length after patch embedding
        self.reduced_len = (max_seq_len + patch_size - 1) // patch_size

        # TimesNet blocks
        self.blocks = nn.ModuleList([
            TimesBlock(d_model, d_ff, top_k=top_k, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, in_channels, T) - raw time series.

        Returns
        -------
        torch.Tensor
            Shape (B, embedding_dim) - L2-normalized embedding.
        """
        B, C, T = x.shape

        # Patch embedding: (B, C, T) -> (B, d_model, T_reduced) -> (B, T_reduced, d_model)
        x = self.patch_embed(x)  # (B, d_model, T_reduced)
        x = x.transpose(1, 2)    # (B, T_reduced, d_model)

        # Detect top-k periods from input
        period_list = detect_top_k_periods(x[:, :, 0].unsqueeze(1) if x.shape[2] == self.d_model else x,
                                           top_k=self.top_k)
        # Fallback: use heuristic periods
        if len(period_list) < self.top_k:
            default_periods = [64, 32, 16][:self.top_k]
            period_list = period_list + default_periods[len(period_list):]

        # Apply TimesNet blocks
        for block in self.blocks:
            x = block(x, period_list)

        x = self.norm(x)

        # Global average pooling: (B, T_reduced, d_model) -> (B, d_model)
        x = x.mean(dim=1)

        # Projection
        x = self.projection(x)  # (B, embedding_dim)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)

        return x


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = TemporalEncoder(
        in_channels=1,
        d_model=128,
        d_ff=256,
        num_layers=4,
        top_k=3,
        embedding_dim=128,
    )
    print(f"TemporalEncoder parameters: {count_parameters(model):,}")

    x = torch.randn(8, 1, 1024)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output norm: {torch.norm(out, dim=1).mean():.4f}")

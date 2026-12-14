"""Single-channel baseline encoders.

Provides temporal-only and text-only baseline models for ablation studies.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal_encoder import TemporalEncoder
from .text_encoder import TextEncoder


class TemporalOnlyEncoder(nn.Module):
    """Temporal-only baseline: just the TimesNet encoder + projection.

    Parameters
    ----------
    projection_dim : int
        Output embedding dimension.
    d_model : int
        Hidden dimension of temporal encoder.
    d_ff : int
        FFN dimension of temporal encoder.
    num_layers : int
        Number of TimesNet blocks.
    top_k : int
        Top-k periods for TimesNet.
    max_seq_len : int
        Maximum time series length.
    """

    def __init__(
        self,
        projection_dim: int = 256,
        d_model: int = 128,
        d_ff: int = 256,
        num_layers: int = 4,
        top_k: int = 3,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.projection_dim = projection_dim
        self.max_seq_len = max_seq_len

        self.temporal_encoder = TemporalEncoder(
            in_channels=1,
            d_model=d_model,
            d_ff=d_ff,
            num_layers=num_layers,
            top_k=top_k,
            embedding_dim=projection_dim,
            max_seq_len=max_seq_len,
        )

    def forward(self, time_series: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Parameters
        ----------
        time_series : torch.Tensor
            Shape (B, 1, T).

        Returns
        -------
        torch.Tensor
            Shape (B, projection_dim) - L2-normalized.
        """
        return self.temporal_encoder(time_series)

    def encode_datasets(self, datasets: list, device: torch.device | None = None) -> torch.Tensor:
        """Encode a list of BenchmarkDataset objects."""
        from ..data.dataset import prepare_temporal_batch

        ts_batch = prepare_temporal_batch(
            datasets, max_length=self.max_seq_len, device=device
        )
        with torch.set_grad_enabled(self.training):
            return self.forward(ts_batch)


class TextOnlyEncoder(nn.Module):
    """Text-only baseline: just the small LLM encoder + projection.

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model name/path.
    projection_dim : int
        Output embedding dimension.
    max_length : int
        Maximum token length.
    pooling : str
        Pooling strategy.
    use_lora : bool
        Whether to use LoRA.
    lora_r, lora_alpha : int
        LoRA parameters.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2-0.5B",
        projection_dim: int = 256,
        max_length: int = 256,
        pooling: str = "last",
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
    ) -> None:
        super().__init__()
        self.projection_dim = projection_dim
        self.max_length = max_length

        self.text_encoder = TextEncoder(
            model_name_or_path=model_name_or_path,
            embedding_dim=projection_dim,
            max_length=max_length,
            pooling=pooling,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            trainable=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_ids : torch.Tensor
            Shape (B, seq_len).
        attention_mask : torch.Tensor, optional
            Shape (B, seq_len).

        Returns
        -------
        torch.Tensor
            Shape (B, projection_dim) - L2-normalized.
        """
        return self.text_encoder(input_ids, attention_mask)

    def encode_datasets(self, datasets: list, device: torch.device | None = None) -> torch.Tensor:
        """Encode a list of BenchmarkDataset objects."""
        from ..data.dataset import prepare_text_batch

        text_batch = prepare_text_batch(
            datasets, self.text_encoder.tokenizer,
            max_length=self.max_length, device=device,
        )
        with torch.set_grad_enabled(self.training):
            return self.forward(
                input_ids=text_batch["input_ids"],
                attention_mask=text_batch["attention_mask"],
            )

    @property
    def tokenizer(self):
        return self.text_encoder.tokenizer


class StatisticalEncoder(nn.Module):
    """Statistical feature MLP baseline.

    Encodes hand-crafted statistical features through an MLP.
    Serves as a simple baseline for comparison.
    """

    def __init__(
        self,
        input_dim: int = 18,
        projection_dim: int = 256,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.projection_dim = projection_dim
        self.input_dim = input_dim

        layers = []
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [projection_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, stat_features: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Parameters
        ----------
        stat_features : torch.Tensor
            Shape (B, input_dim) - normalized statistical features.

        Returns
        -------
        torch.Tensor
            Shape (B, projection_dim) - L2-normalized.
        """
        x = self.mlp(stat_features)
        return F.normalize(x, p=2, dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test temporal-only
    model = TemporalOnlyEncoder(projection_dim=256)
    print(f"TemporalOnlyEncoder params: {count_parameters(model):,}")
    x = torch.randn(4, 1, 1024)
    out = model(x)
    print(f"  Output shape: {out.shape}, norm: {torch.norm(out, dim=1).mean():.4f}")

    # Test text-only
    model2 = TextOnlyEncoder(model_name_or_path="Qwen/Qwen2-0.5B", projection_dim=256)
    print(f"TextOnlyEncoder trainable params: {count_parameters(model2):,}")

    # Test statistical
    model3 = StatisticalEncoder(input_dim=18, projection_dim=256)
    print(f"StatisticalEncoder params: {count_parameters(model3):,}")
    x3 = torch.randn(4, 18)
    out3 = model3(x3)
    print(f"  Output shape: {out3.shape}, norm: {torch.norm(out3, dim=1).mean():.4f}")

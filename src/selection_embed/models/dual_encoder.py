"""Dual-channel selection encoder combining temporal and text streams.

Two-stream architecture:
- Temporal stream: TimesNet encoder over raw time series (perceptual channel)
- Text stream: Small LLM over textual dataset description (cognitive channel)

Fusion options:
- concat: Simple concatenation of both embeddings
- gate: Learned gating mechanism that dynamically weighs the two channels

Final output: 256d L2-normalized embedding.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal_encoder import TemporalEncoder
from .text_encoder import TextEncoder


class DualChannelEncoder(nn.Module):
    """Dual-channel selection-aware dataset encoder.

    Parameters
    ----------
    temporal_model_name : str
        Temporal encoder type ("timesnet" for now).
    text_model_name : str
        HuggingFace model name/path for the text encoder.
    projection_dim : int
        Final embedding dimension (default 256).
    temporal_dim : int
        Temporal stream embedding dimension (default 128).
    text_dim : int
        Text stream embedding dimension (default 128).
    fusion_mode : str
        Fusion strategy: "concat" or "gate".
    max_ts_length : int
        Maximum time series length for temporal encoder.
    max_text_length : int
        Maximum token length for text encoder.
    use_lora : bool
        Whether to use LoRA for text encoder (default: full fine-tune).
    lora_r : int
        LoRA rank.
    lora_alpha : int
        LoRA alpha.
    temporal_d_model : int
        Hidden dimension for temporal encoder.
    temporal_num_layers : int
        Number of TimesNet blocks.
    temporal_top_k : int
        Top-k periods for TimesNet.
    text_pooling : str
        Text encoder pooling strategy.
    """

    def __init__(
        self,
        temporal_model_name: str = "timesnet",
        text_model_name: str = "Qwen/Qwen2-0.5B",
        projection_dim: int = 256,
        temporal_dim: int = 128,
        text_dim: int = 128,
        fusion_mode: str = "concat",
        max_ts_length: int = 1024,
        max_text_length: int = 256,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        temporal_d_model: int = 128,
        temporal_d_ff: int = 256,
        temporal_num_layers: int = 4,
        temporal_top_k: int = 3,
        text_pooling: str = "last",
        meta_feature_dim: int = 18,  # Dimension of statistical meta features for gate
    ) -> None:
        super().__init__()

        if fusion_mode not in ("concat", "gate"):
            raise ValueError(f"fusion_mode must be 'concat' or 'gate', got {fusion_mode!r}")

        self.projection_dim = projection_dim
        self.temporal_dim = temporal_dim
        self.text_dim = text_dim
        self.fusion_mode = fusion_mode
        self.max_ts_length = max_ts_length
        self.max_text_length = max_text_length
        self.meta_feature_dim = meta_feature_dim

        # --- Temporal stream ---
        if temporal_model_name == "timesnet":
            self.temporal_encoder = TemporalEncoder(
                in_channels=1,
                d_model=temporal_d_model,
                d_ff=temporal_d_ff,
                num_layers=temporal_num_layers,
                top_k=temporal_top_k,
                embedding_dim=temporal_dim,
                max_seq_len=max_ts_length,
            )
        else:
            raise ValueError(f"Unknown temporal model: {temporal_model_name}")

        # --- Text stream ---
        self.text_encoder = TextEncoder(
            model_name_or_path=text_model_name,
            embedding_dim=text_dim,
            max_length=max_text_length,
            pooling=text_pooling,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            trainable=True,
        )

        # --- Fusion ---
        if fusion_mode == "gate":
            # Gate network takes both embeddings + meta features and produces scalar weights
            # Gate input: temporal_emb + text_emb + meta_features
            gate_input_dim = temporal_dim + text_dim + meta_feature_dim
            gate_hidden = gate_input_dim // 2
            self.gate_network = nn.Sequential(
                nn.Linear(gate_input_dim, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),  # Single scalar: text_weight (0-1)
                nn.Sigmoid(),
            )
            # For gate mode, temporal_dim and text_dim must match for weighted sum
            if temporal_dim != text_dim:
                raise ValueError(
                    f"gate fusion requires temporal_dim == text_dim "
                    f"(got {temporal_dim} vs {text_dim})"
                )
            # Output is projected to projection_dim
            self.final_projection = nn.Linear(temporal_dim, projection_dim)
        else:  # concat mode
            if projection_dim != temporal_dim + text_dim:
                # Add a projection layer if dimensions don't match
                self.final_projection = nn.Linear(temporal_dim + text_dim, projection_dim)
            else:
                self.final_projection = nn.Identity()

    def forward(
        self,
        time_series: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        meta_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        time_series : torch.Tensor
            Shape (B, 1, T) - raw time series.
        input_ids : torch.Tensor
            Shape (B, seq_len) - tokenized text.
        attention_mask : torch.Tensor, optional
            Shape (B, seq_len) - attention mask.
        meta_features : torch.Tensor, optional
            Shape (B, meta_feature_dim) - statistical meta features for gate.

        Returns
        -------
        torch.Tensor
            Shape (B, projection_dim) - L2-normalized dual-channel embedding.
        """
        # Temporal stream
        temporal_emb = self.temporal_encoder(time_series)  # (B, temporal_dim)

        # Text stream
        text_emb = self.text_encoder(input_ids, attention_mask)  # (B, text_dim)

        # Fusion
        if self.fusion_mode == "gate":
            # Gate input: temporal_emb + text_emb + meta_features
            if meta_features is None:
                # Fallback: zero meta features
                meta_features = torch.zeros(
                    temporal_emb.size(0), self.meta_feature_dim,
                    device=temporal_emb.device, dtype=temporal_emb.dtype
                )
            gate_input = torch.cat([temporal_emb, text_emb, meta_features], dim=-1)
            # Gate value: text weight (0=all temporal, 1=all text)
            text_weight = self.gate_network(gate_input)  # (B, 1) in [0, 1]
            temporal_weight = 1.0 - text_weight  # (B, 1)

            # Weighted sum
            fused = temporal_weight * temporal_emb + text_weight * text_emb  # (B, temporal_dim)

            # Final projection
            output = self.final_projection(fused)  # (B, projection_dim)

            # Store gate weights for analysis
            self._last_gate_weights = torch.cat([temporal_weight, text_weight], dim=-1).detach()
        else:  # concat mode
            combined = torch.cat([temporal_emb, text_emb], dim=-1)  # (B, temporal_dim + text_dim)
            output = self.final_projection(combined)  # (B, projection_dim)

        # L2 normalize
        output = F.normalize(output, p=2, dim=1)

        return output

    def encode_datasets(self, datasets: list, device: torch.device | None = None) -> torch.Tensor:
        """Encode a list of BenchmarkDataset objects into embeddings.

        Parameters
        ----------
        datasets : list[BenchmarkDataset]
            List of dataset objects.
        device : torch.device, optional
            Device to use.

        Returns
        -------
        torch.Tensor
            Shape (len(datasets), projection_dim) - L2-normalized embeddings.
        """
        from ..data.dataset import (
            prepare_temporal_batch, prepare_text_batch,
            prepare_stat_features_batch,
        )

        # Prepare temporal input
        ts_batch = prepare_temporal_batch(
            datasets, max_length=self.max_ts_length, device=device
        )

        # Prepare text input
        text_batch = prepare_text_batch(
            datasets, self.text_encoder.tokenizer,
            max_length=self.max_text_length, device=device,
        )

        # Prepare meta features for gate
        if self.fusion_mode == "gate":
            meta_batch = prepare_stat_features_batch(datasets, device=device)
        else:
            meta_batch = None

        # Forward pass
        with torch.set_grad_enabled(self.training):
            embeddings = self.forward(
                time_series=ts_batch,
                input_ids=text_batch["input_ids"],
                attention_mask=text_batch["attention_mask"],
                meta_features=meta_batch,
            )

        return embeddings

    def get_gate_weights(self) -> torch.Tensor | None:
        """Get the last computed gate weights (for analysis)."""
        return getattr(self, "_last_gate_weights", None)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = DualChannelEncoder(
        temporal_model_name="timesnet",
        text_model_name="Qwen/Qwen2-0.5B",
        projection_dim=256,
        temporal_dim=128,
        text_dim=128,
        fusion_mode="concat",
    )
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"  Temporal encoder: {count_parameters(model.temporal_encoder):,}")
    print(f"  Text encoder (trainable): {count_parameters(model.text_encoder):,}")

    # Test forward
    x_ts = torch.randn(4, 1, 1024)
    x_text = torch.randint(0, 1000, (4, 128))
    out = model(x_ts, x_text)
    print(f"Output shape: {out.shape}")
    print(f"Output norm: {torch.norm(out, dim=1).mean():.4f}")

"""Text encoder using small LLM for selection embedding.

Uses a small LLM (Qwen2-0.5B, TinyLlama-1.1B, etc.) to encode textual
dataset descriptions into a fixed-dimensional embedding.

Key difference from ChatTS baseline: the LLM is FULLY FINE-TUNED, not frozen.
This gives far more effective trainable parameters despite the smaller model size.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder(nn.Module):
    """Small LLM-based text encoder for selection embedding.

    Takes textual dataset descriptions and produces an embedding_dim-dimensional
    embedding via last-token pooling + projection head.

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model name or local path.
    embedding_dim : int
        Output embedding dimension.
    max_length : int
        Maximum token length for text input.
    pooling : str
        Pooling strategy: "last" (last token), "mean", or "cls".
    use_lora : bool
        Whether to use LoRA instead of full fine-tuning.
    lora_r : int
        LoRA rank (if use_lora).
    lora_alpha : int
        LoRA alpha (if use_lora).
    """

    def __init__(
        self,
        model_name_or_path: str,
        embedding_dim: int = 128,
        max_length: int = 256,
        pooling: str = "last",
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.pooling = pooling
        self.use_lora = use_lora

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            use_fast=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )

        # Get hidden size
        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.model.config, "text_config"):
            hidden_size = getattr(self.model.config.text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(f"Cannot determine hidden_size from model config: {model_name_or_path}")
        self.hidden_size = int(hidden_size)

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, embedding_dim),
        )

        # Set up training
        if trainable:
            if use_lora:
                self._setup_lora(lora_r, lora_alpha, lora_dropout)
            else:
                # Full fine-tune
                for param in self.model.parameters():
                    param.requires_grad = True
        else:
            for param in self.model.parameters():
                param.requires_grad = False

    def _setup_lora(self, r: int, alpha: int, dropout: float) -> None:
        """Set up LoRA for the model."""
        try:
            from peft import LoraConfig, get_peft_model

            # Find target modules (common for most LLMs)
            target_modules = self._get_lora_target_modules()

            lora_config = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=target_modules,
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        except ImportError:
            # Fallback: just train the projection head
            print("WARNING: peft not available, training projection head only")
            for param in self.model.parameters():
                param.requires_grad = False

    def _get_lora_target_modules(self) -> list[str]:
        """Get appropriate LoRA target modules based on model architecture."""
        model_type = getattr(self.model.config, "model_type", "")
        if "qwen" in model_type.lower() or "qwen2" in model_type.lower():
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "llama" in model_type.lower():
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            # Default: query and value projections
            return ["q_proj", "v_proj"]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_ids : torch.Tensor
            Shape (B, seq_len) - token IDs.
        attention_mask : torch.Tensor, optional
            Shape (B, seq_len) - attention mask.

        Returns
        -------
        torch.Tensor
            Shape (B, embedding_dim) - L2-normalized embeddings.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        # Get the last hidden state
        hidden_states = outputs.hidden_states[-1]  # (B, seq_len, hidden_size)

        # Pooling
        if self.pooling == "last":
            # Last non-padding token
            if attention_mask is not None:
                # Find the position of the last non-padding token
                seq_lengths = (attention_mask.sum(dim=1) - 1).long()  # (B,)
                batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device).long()
                pooled = hidden_states[batch_indices, seq_lengths]  # (B, hidden_size)
            else:
                pooled = hidden_states[:, -1, :]  # (B, hidden_size)
        elif self.pooling == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()  # (B, seq_len, 1)
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            else:
                pooled = hidden_states.mean(dim=1)
        elif self.pooling == "cls":
            pooled = hidden_states[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")

        # Projection
        x = self.projection(pooled)  # (B, embedding_dim)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)

        return x

    def encode_texts(self, texts: list[str], device: torch.device | None = None) -> torch.Tensor:
        """Encode a list of text strings into embeddings.

        Parameters
        ----------
        texts : list[str]
            List of text descriptions.
        device : torch.device, optional
            Device to use.

        Returns
        -------
        torch.Tensor
            Shape (len(texts), embedding_dim) - L2-normalized embeddings.
        """
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.set_grad_enabled(self.training):
            embeddings = self.forward(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
        return embeddings


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    print("Testing TextEncoder with Qwen2-0.5B...")
    encoder = TextEncoder(
        model_name_or_path="Qwen/Qwen2-0.5B",
        embedding_dim=128,
        max_length=256,
        pooling="last",
        trainable=True,
    )
    print(f"Total parameters: {sum(p.numel() for p in encoder.parameters()):,}")
    print(f"Trainable parameters: {count_parameters(encoder):,}")

    texts = [
        "Dataset: MGAB\nLength: 1024, Dimension: 1\nProperties: univariate, stationary, has pattern, strong periodicity, low noise",
        "Dataset: Yahoo\nLength: 1440, Dimension: 1\nProperties: univariate, has trend, medium noise",
    ]
    embs = encoder.encode_texts(texts)
    print(f"Embedding shape: {embs.shape}")
    print(f"Embedding norms: {torch.norm(embs, dim=1)}")
    print(f"Cosine similarity: {torch.matmul(embs[0], embs[1]):.4f}")

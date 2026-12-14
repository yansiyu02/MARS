"""Training utilities for selection embedding models."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any


def get_optimizer_grouped_parameters(
    model,
    *,
    llm_lr: float = 1e-5,
    encoder_lr: float = 1e-4,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Create parameter groups with different learning rates.

    LLM gets lower LR, temporal encoder and projection heads get higher LR.

    Parameters
    ----------
    model : nn.Module
        The model to optimize.
    llm_lr : float
        Learning rate for LLM parameters.
    encoder_lr : float
        Learning rate for temporal encoder and projection heads.
    weight_decay : float
        Weight decay coefficient.

    Returns
    -------
    list[dict]
        Parameter groups for optimizer.
    """
    # Identify parameter groups
    llm_params = []
    temporal_params = []
    projection_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if "text_encoder.model" in name:
            llm_params.append(param)
        elif "temporal_encoder" in name:
            temporal_params.append(param)
        elif "projection" in name or "gate_network" in name or "final_projection" in name:
            projection_params.append(param)
        else:
            other_params.append(param)

    param_groups = []

    if llm_params:
        param_groups.append({
            "params": llm_params,
            "lr": llm_lr,
            "weight_decay": weight_decay,
            "name": "llm",
        })

    if temporal_params:
        param_groups.append({
            "params": temporal_params,
            "lr": encoder_lr,
            "weight_decay": weight_decay,
            "name": "temporal_encoder",
        })

    if projection_params:
        param_groups.append({
            "params": projection_params,
            "lr": encoder_lr,
            "weight_decay": weight_decay,
            "name": "projection",
        })

    if other_params:
        param_groups.append({
            "params": other_params,
            "lr": encoder_lr,
            "weight_decay": weight_decay,
            "name": "other",
        })

    # Fallback: if no groups were identified, use all params with encoder_lr
    if not param_groups:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                         "lr": encoder_lr, "weight_decay": weight_decay}]

    return param_groups


def get_cosine_schedule_with_warmup(
    optimizer,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
):
    """Create a cosine learning rate schedule with warmup.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer.
    num_warmup_steps : int
        Number of warmup steps.
    num_training_steps : int
        Total number of training steps.
    num_cycles : float
        Number of cosine cycles.

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR
        Learning rate scheduler.
    """
    import torch

    def lr_lambda(current_step):
        # Warmup
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    step: int,
    best_metric: float,
    output_dir: str | Path,
    *,
    is_best: bool = False,
) -> None:
    """Save a training checkpoint.

    Saves trainable parameters only (the LLM itself is saved via HF save_pretrained
    only for best checkpoint to save disk space).
    """
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save trainable state dict (excludes frozen LLM params if any)
    trainable_state = {
        name: param.cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    checkpoint = {
        "epoch": epoch,
        "step": step,
        "best_metric": best_metric,
        "trainable_state_dict": trainable_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    }

    # Save latest
    torch.save(checkpoint, output_dir / "checkpoint_latest.pt")

    # Save best
    if is_best:
        torch.save(checkpoint, output_dir / "checkpoint_best.pt")

        # Also save full model config for best checkpoint
        model_path = output_dir / "best_model"
        model_path.mkdir(parents=True, exist_ok=True)

        # Save text encoder (LLM + tokenizer) if it has trainable params
        if hasattr(model, "text_encoder") and any(
            p.requires_grad for p in model.text_encoder.parameters()
        ):
            try:
                model.text_encoder.model.save_pretrained(model_path / "text_encoder")
                model.text_encoder.tokenizer.save_pretrained(model_path / "text_encoder")
            except Exception:
                pass  # Skip if save fails (e.g. LoRA models need different save)


def load_checkpoint(
    model,
    checkpoint_path: str | Path,
    optimizer=None,
    scheduler=None,
    *,
    device: str = "cpu",
) -> dict:
    """Load a training checkpoint.

    Returns checkpoint metadata dict.
    """
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Load trainable parameters
    trainable_state = checkpoint.get("trainable_state_dict", {})
    model_state = model.state_dict()

    # Update only the trainable parameters
    updated_state = dict(model_state)
    for name, param in trainable_state.items():
        if name in updated_state:
            updated_state[name] = param
        else:
            print(f"Warning: parameter {name} in checkpoint not found in model")

    model.load_state_dict(updated_state)

    # Load optimizer and scheduler if provided
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return {
        "epoch": checkpoint.get("epoch", 0),
        "step": checkpoint.get("step", 0),
        "best_metric": checkpoint.get("best_metric", 0.0),
    }

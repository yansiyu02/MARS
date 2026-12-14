"""Loss functions for selection embedding training.

1. Contrastive triplet loss (InfoNCE-style)
2. Listwise regret loss (ListNet-style KL divergence)
3. Multi-task loss (weighted combination)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Contrastive triplet loss
# ---------------------------------------------------------------------------

def contrastive_triplet_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE-style contrastive loss for triplets.

    For each query, treats the positive as the correct match among all
    candidates (batch of positives + negatives).

    Parameters
    ----------
    query : torch.Tensor
        Shape (B, D) - query embeddings.
    positive : torch.Tensor
        Shape (B, D) - positive (high selection similarity) embeddings.
    negative : torch.Tensor
        Shape (B, D) - negative (low selection similarity) embeddings.
    temperature : float
        Temperature scaling for logits.

    Returns
    -------
    torch.Tensor
        Scalar loss value.
    """
    B = query.shape[0]

    # Build candidate matrix: (pos_0, pos_1, ..., pos_B, neg_0, neg_1, ..., neg_B)
    # Shape: (2B, D)
    candidates = torch.cat([positive, negative], dim=0)

    # Compute similarities: (B, 2B)
    logits = query @ candidates.T / temperature

    # Labels: query_i should match positive_i (index i)
    labels = torch.arange(B, device=query.device)

    return F.cross_entropy(logits, labels)


# ---------------------------------------------------------------------------
# Listwise regret loss
# ---------------------------------------------------------------------------

def listwise_regret_loss(
    query_emb: torch.Tensor,
    candidate_embs: torch.Tensor,
    regrets: torch.Tensor,
    *,
    temperature: float = 0.07,
    temperature_true: float = 0.05,
) -> torch.Tensor:
    """ListNet-style listwise ranking loss supervised by transfer regret.

    Computes cross-entropy between predicted similarity distribution and
    ground-truth distribution derived from negative transfer regret
    (lower regret -> higher probability).

    Parameters
    ----------
    query_emb : torch.Tensor
        Shape (B, D) - query embeddings.
    candidate_embs : torch.Tensor
        Shape (B, list_size, D) - candidate embeddings.
    regrets : torch.Tensor
        Shape (B, list_size) - transfer regret values (lower = better).
    temperature : float
        Temperature for predicted similarity distribution.
    temperature_true : float
        Temperature for ground-truth distribution. Smaller = sharper.

    Returns
    -------
    torch.Tensor
        Scalar loss value.
    """
    B, list_size, D = candidate_embs.shape

    # Compute pairwise similarities: (B, list_size)
    similarities = (query_emb.unsqueeze(1) @ candidate_embs.transpose(1, 2)).squeeze(1)
    similarities = similarities / temperature

    # Predicted log-probabilities
    log_p_pred = F.log_softmax(similarities, dim=1)

    # Ground truth: softmax over -regrets
    p_true = F.softmax(-regrets / temperature_true, dim=1)

    # Cross-entropy loss (equivalent to KL div minus entropy of p_true)
    loss = -(p_true * log_p_pred).sum(dim=1).mean()

    return loss


# ---------------------------------------------------------------------------
# Multi-task loss
# ---------------------------------------------------------------------------

def multi_task_loss(
    query_emb: torch.Tensor,
    positive_emb: torch.Tensor,
    negative_emb: torch.Tensor,
    candidate_embs: torch.Tensor | None = None,
    regrets: torch.Tensor | None = None,
    *,
    listwise_lambda: float = 0.5,
    contrastive_temperature: float = 0.07,
    listwise_temperature: float = 0.07,
    listwise_temperature_true: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-task loss combining contrastive and listwise objectives.

    Parameters
    ----------
    query_emb : torch.Tensor
        Shape (B, D) - query embeddings.
    positive_emb : torch.Tensor
        Shape (B, D) - positive embeddings.
    negative_emb : torch.Tensor
        Shape (B, D) - negative embeddings.
    candidate_embs : torch.Tensor, optional
        Shape (B, list_size, D) - listwise candidate embeddings.
    regrets : torch.Tensor, optional
        Shape (B, list_size) - listwise regret values.
    listwise_lambda : float
        Weight for listwise loss. total = (1-lambda)*contrastive + lambda*listwise.
    contrastive_temperature : float
        Temperature for contrastive loss.
    listwise_temperature : float
        Temperature for listwise predicted distribution.
    listwise_temperature_true : float
        Temperature for listwise ground-truth distribution.

    Returns
    -------
    tuple[torch.Tensor, dict[str, float]]
        Total loss and dict of individual loss values.
    """
    loss_dict = {}

    # Contrastive loss
    l_contrastive = contrastive_triplet_loss(
        query_emb, positive_emb, negative_emb,
        temperature=contrastive_temperature,
    )
    loss_dict["contrastive"] = float(l_contrastive.item())

    if candidate_embs is not None and regrets is not None:
        # Listwise loss
        l_listwise = listwise_regret_loss(
            query_emb, candidate_embs, regrets,
            temperature=listwise_temperature,
            temperature_true=listwise_temperature_true,
        )
        loss_dict["listwise"] = float(l_listwise.item())

        # Combined loss
        total = (1.0 - listwise_lambda) * l_contrastive + listwise_lambda * l_listwise
        loss_dict["total"] = float(total.item())
    else:
        total = l_contrastive
        loss_dict["total"] = float(total.item())

    return total, loss_dict

"""Case memory backed by selection-embedding encoders (ChatTS / dual-gate)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from .paths import resolve_text_model
from .data import BenchmarkDataset
from .elite_memory import build_elite_memory
from .memory import RetrievedCase, candidate_family, compute_base_rates
from .skill_reranker import SkillReranker


class SelectionEmbeddingCaseMemory:
    """Nearest-neighbor memory using `ChatTS/chatts/selection_embedding/train.py`.

    This class intentionally keeps the dependency optional. The standalone
    AgenticSelection package only imports ChatTS when this memory backend is
    explicitly used.
    """

    def __init__(
        self,
        datasets: list[BenchmarkDataset],
        *,
        encoder_path: str | Path,
        chatts_repo: str | Path,
        base_model_path: str | Path | None = None,
        device: str = "cuda",
        batch_size: int = 8,
        max_ts_length: int | None = None,
        projection_dim: int = 256,
        dtype: str = "bfloat16",
        elite_mode: bool = False,
        elite_top_fraction: float = 0.5,
        elite_min_count: int = 10,
        elite_diversity_weight: float = 0.3,
        elite_consolidate: bool = True,
        elite_consolidation_threshold: float = 0.92,
        skill_reranker: SkillReranker | None = None,
    ) -> None:
        self.datasets = list(datasets)
        self.encoder_path = Path(encoder_path)
        self.chatts_repo = Path(chatts_repo)
        self.base_model_path = Path(base_model_path) if base_model_path is not None else self.encoder_path
        self.device_name = device
        self.batch_size = batch_size
        self.max_ts_length = max_ts_length
        self.projection_dim = projection_dim
        self.dtype = dtype
        self.elite_mode = elite_mode
        self.elite_info: dict[str, Any] | None = None
        self.base_rates = compute_base_rates(self.datasets)
        self.skill_reranker = skill_reranker
        self.model = self._load_encoder()
        self.embeddings = self._encode_datasets(self.datasets)
        self.elite_case_library: Any = None  # built lazily on first contrastive search
        if elite_mode:
            self._apply_elite_mode(
                top_fraction=elite_top_fraction,
                min_count=elite_min_count,
                diversity_weight=elite_diversity_weight,
                consolidate=elite_consolidate,
                consolidation_threshold=elite_consolidation_threshold,
            )

    def search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
    ) -> list[RetrievedCase]:
        if not self.datasets:
            return []
        query_embedding = self._encode_datasets([query])[0]
        similarities = self.embeddings @ query_embedding
        order = np.argsort(-similarities)
        cases = []
        for index in order:
            dataset = self.datasets[int(index)]
            if exclude_dataset_id is not None and dataset.dataset_id == exclude_dataset_id:
                continue
            ranked = dataset.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=dataset.dataset_id,
                    file_name=dataset.file_name,
                    retrieval_score=float(similarities[int(index)]),
                    top_candidates=[candidate.candidate_id for candidate in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=dataset.meta_features,
                )
            )
            if len(cases) >= top_m:
                break
        if self.skill_reranker is not None:
            cases = self.skill_reranker.rerank(
                cases,
                query.meta_features,
                query.file_name,
            )
        return cases

    def guided_search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        guidance: dict | None = None,
        exclude_dataset_id: str | None = None,
        family_bonus_weight: float = 0.2,
        diversity_lambda: float = 0.7,
    ) -> list[RetrievedCase]:
        """Critic-guided memory retrieval.

        Applies critic-specified retrieval strategy on top of base embedding
        similarity.  Supports four modes:

        * ``similarity`` — plain embedding nearest-neighbour (same as ``search``).
        * ``family_biased`` — boost cases whose top-ranked candidates belong to
          the requested target families.
        * ``diversity`` — MMR re-ranking to promote case diversity.
        * ``contrastive`` — mix of top-similar (positive) and high-regret
          similar (negative hard) cases for actor contrastive learning.
        """
        if not self.datasets:
            return []
        if not guidance:
            return self.search(query, top_m=top_m, exclude_dataset_id=exclude_dataset_id)

        query_embedding = self._encode_datasets([query])[0]
        similarities = self.embeddings @ query_embedding  # (n_datasets,)
        n_datasets = len(self.datasets)

        # Build exclude mask
        exclude_mask = np.zeros(n_datasets, dtype=bool)
        if exclude_dataset_id is not None:
            for i, ds in enumerate(self.datasets):
                if ds.dataset_id == exclude_dataset_id:
                    exclude_mask[i] = True
                    break

        priority = guidance.get("retrieval_priority", "similarity")
        target_families = guidance.get("target_families", []) or []
        num_more = int(guidance.get("num_more_cases") or top_m)
        actual_top_m = max(top_m, num_more)

        scores = similarities.copy()

        # --- contrastive mode (positive + hard negative cases) --------------
        if priority == "contrastive" and self.elite_case_library is not None:
            return self._contrastive_search(
                query_embedding=query_embedding,
                top_m=actual_top_m,
                exclude_dataset_id=exclude_dataset_id,
                negative_ratio=float(guidance.get("negative_ratio", 0.25) or 0.25),
            )

        # --- family-biased bonus -------------------------------------------
        if priority == "family_biased" and target_families:
            bonus = _compute_family_bonus(self.datasets, target_families)
            scores = scores + family_bonus_weight * bonus

        # --- mask excluded --------------------------------------------------
        scores[exclude_mask] = -np.inf

        # --- diversity (MMR) ------------------------------------------------
        if priority == "diversity":
            selected_indices = _mmr_select(
                scores,
                self.embeddings,
                top_k=actual_top_m,
                lambda_=diversity_lambda,
            )
        else:
            order = np.argsort(-scores)
            selected_indices = [int(i) for i in order if not exclude_mask[int(i)]][:actual_top_m]

        # --- build RetrievedCase list ---------------------------------------
        cases = []
        for idx in selected_indices:
            dataset = self.datasets[int(idx)]
            ranked = dataset.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=dataset.dataset_id,
                    file_name=dataset.file_name,
                    retrieval_score=float(scores[int(idx)]),
                    top_candidates=[candidate.candidate_id for candidate in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=dataset.meta_features,
                )
            )
            if len(cases) >= actual_top_m:
                break
        if self.skill_reranker is not None:
            cases = self.skill_reranker.rerank(
                cases,
                query.meta_features,
                query.file_name,
            )
        return cases

    def _contrastive_search(
        self,
        *,
        query_embedding: np.ndarray,
        top_m: int,
        exclude_dataset_id: str | None,
        negative_ratio: float = 0.25,
    ) -> list[RetrievedCase]:
        """Contrastive retrieval: positive (similar+good) + hard negative (similar+bad) cases.

        This uses the EliteCaseLibrary to find similar-looking cases that were
        actually failures (high regret), so the actor can learn what to avoid.
        """
        from .elite_memory import EliteCaseLibrary

        # Build library on first use
        if self.elite_case_library is None:
            self.elite_case_library = EliteCaseLibrary(
                self.datasets,
                self.embeddings,
                positive_ratio=0.3,
                negative_ratio=0.3,
            )

        neg_count = max(1, int(top_m * negative_ratio))
        pos_count = top_m - neg_count

        top_indices, neg_indices = self.elite_case_library.search_with_negatives(
            query_embedding,
            top_m=pos_count,
            negative_count=neg_count,
            exclude_dataset_id=exclude_dataset_id,
        )

        # Build RetrievedCase list, with negatives tagged via retrieval_score
        cases = []
        for idx in top_indices:
            ds = self.datasets[int(idx)]
            ranked = ds.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=ds.dataset_id,
                    file_name=ds.file_name,
                    retrieval_score=float(self.embeddings[idx] @ query_embedding),
                    top_candidates=[c.candidate_id for c in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=ds.meta_features,
                )
            )
        # Negatives are appended at the end with a negative score marker
        for idx in neg_indices:
            ds = self.datasets[int(idx)]
            ranked = ds.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=ds.dataset_id,
                    file_name=ds.file_name,
                    retrieval_score=-1.0,  # negative marker
                    top_candidates=[c.candidate_id for c in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=ds.meta_features,
                )
            )
        return cases

    def aggregate_model_prior(
        self,
        cases: list[RetrievedCase],
        *,
        candidate_ids: set[str] | None = None,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        weights: dict[str, float] = {}
        for case in cases:
            weight = max(float(case.retrieval_score), 0.0)
            ranked = case.ranked_candidates
            total = max(len(ranked), 1)
            for candidate in ranked:
                if candidate_ids is not None and candidate.candidate_id not in candidate_ids:
                    continue
                rank_utility = max(0.0, (total - candidate.local_rank + 1.0) / total)
                metric_utility = float(candidate.metrics.get("vus_pr", 0.0))
                utility = 0.65 * rank_utility + 0.35 * metric_utility
                scores[candidate.candidate_id] = scores.get(candidate.candidate_id, 0.0) + weight * utility
                weights[candidate.candidate_id] = weights.get(candidate.candidate_id, 0.0) + weight
        return {
            candidate_id: scores[candidate_id] / max(weights[candidate_id], 1e-8)
            for candidate_id in scores
        }

    def _load_encoder(self) -> Any:
        if not self.chatts_repo.exists():
            raise FileNotFoundError(f"ChatTS repo does not exist: {self.chatts_repo}")
        if not self.encoder_path.exists():
            raise FileNotFoundError(f"Selection embedding checkpoint does not exist: {self.encoder_path}")
        if str(self.chatts_repo) not in sys.path:
            sys.path.insert(0, str(self.chatts_repo))

        import torch
        from chatts.selection_embedding.train import SelectionAwareChatTSEncoder

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(self.dtype)
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

        model = SelectionAwareChatTSEncoder(
            str(self.base_model_path),
            projection_dim=self.projection_dim,
            train_llm=False,
            train_ts_encoder=False,
            max_ts_length=self.max_ts_length,
            torch_dtype=torch_dtype,
        )
        _maybe_load_lora_adapter(model, self.encoder_path)
        projection_path = self.encoder_path / "projection.pt"
        ts_encoder_path = self.encoder_path / "ts_encoder.pt"
        if not projection_path.exists() or not ts_encoder_path.exists():
            raise FileNotFoundError(
                f"Expected projection.pt and ts_encoder.pt under {self.encoder_path}. "
                "Pass --encoder_path to the directory containing the trained selection-embedding weights."
            )
        state_device = "cpu"
        model.projection.load_state_dict(torch.load(projection_path, map_location=state_device))
        model._get_ts_encoder().load_state_dict(torch.load(ts_encoder_path, map_location=state_device))
        model.eval()
        model.to(torch.device(self.device_name))
        return model

    def _encode_datasets(self, datasets: list[BenchmarkDataset]) -> np.ndarray:
        if not datasets:
            return np.zeros((0, self.projection_dim), dtype=np.float32)

        import torch

        device = torch.device(self.device_name)
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(datasets), self.batch_size):
                batch = datasets[start : start + self.batch_size]
                records = [_dataset_to_encoder_record(dataset) for dataset in batch]
                encoded = self._encode_records_with_input_cast(records, device=device)
                embeddings.append(encoded.detach().cpu().float().numpy())
        return np.concatenate(embeddings, axis=0)

    def _encode_records_with_input_cast(self, records: list[dict[str, Any]], *, device: Any) -> Any:
        """Encode records while matching time-series tensor dtype to model weights.

        ChatTS' training helper leaves processor-produced floating tensors as
        float32. When the base model is loaded in bfloat16/float16, the
        ts_encoder receives float32 inputs and PyTorch raises a Linear dtype
        mismatch. This local encode path mirrors ChatTS' `encode_records` but
        casts floating inputs to the dtype of the loaded ts_encoder.
        """

        import torch
        import torch.nn.functional as F

        batch = self.model.make_batch(records)
        inputs = self.model.processor(
            text=batch.texts,
            timeseries=batch.timeseries,
            padding=True,
            return_tensors="pt",
        )
        input_dtype = _first_parameter_dtype(self.model._get_ts_encoder())
        moved_inputs = {}
        for key, value in inputs.items():
            if torch.is_tensor(value) and torch.is_floating_point(value):
                moved_inputs[key] = value.to(device=device, dtype=input_dtype)
            elif hasattr(value, "to"):
                moved_inputs[key] = value.to(device)
            else:
                moved_inputs[key] = value

        outputs = self.model.model(
            **moved_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]
        last_token_index = moved_inputs["attention_mask"].sum(dim=1).clamp(min=1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=device), last_token_index]
        projection_dtype = _first_parameter_dtype(self.model.projection)
        return F.normalize(self.model.projection(pooled.to(dtype=projection_dtype)), dim=-1)

    def _apply_elite_mode(
        self,
        *,
        top_fraction: float = 0.5,
        min_count: int = 10,
        diversity_weight: float = 0.3,
        consolidate: bool = True,
        consolidation_threshold: float = 0.92,
    ) -> None:
        """Apply elite pool + consolidation to reduce memory size and noise.

        Replaces ``self.datasets`` and ``self.embeddings`` with the elite subset.
        Stores build statistics in ``self.elite_info``.
        """
        elite_datasets, elite_embeddings, info = build_elite_memory(
            self,
            top_fraction=top_fraction,
            min_elite_count=min_count,
            diversity_weight=diversity_weight,
            consolidate=consolidate,
            consolidation_threshold=consolidation_threshold,
        )
        self.datasets = elite_datasets
        self.embeddings = elite_embeddings
        self.base_rates = compute_base_rates(self.datasets)
        self.elite_info = info


def _dataset_to_encoder_record(dataset: BenchmarkDataset) -> dict[str, Any]:
    return {
        "dataset_id": dataset.dataset_id,
        "file_name": dataset.file_name,
        "time_series": dataset.time_series,
        "meta_features": _encoder_meta_features(dataset.time_series, dataset.meta_features),
    }


def _encoder_meta_features(time_series: Any, provided_meta: dict[str, Any] | None) -> dict[str, Any]:
    """Match ChatTS selection-embedding train-time meta construction."""

    meta_features = _extract_encoder_meta_features(time_series)
    if not provided_meta:
        return meta_features
    for key, value in provided_meta.items():
        if key == "dataset_name":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            meta_features[key] = value
    return meta_features


def _extract_encoder_meta_features(time_series: Any) -> dict[str, Any]:
    arr = np.asarray(time_series, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)

    values = arr[np.isfinite(arr)]
    if values.size == 0:
        values = np.array([0.0])

    length = int(arr.shape[0])
    dims = int(arr.shape[1])
    x = np.arange(length, dtype=np.float64)
    y = np.nanmean(arr, axis=1) if length else np.array([0.0])
    y = np.nan_to_num(y, nan=float(np.nanmean(values)))
    slope = float(np.polyfit(x, y, 1)[0]) if length > 1 else 0.0
    diff = np.diff(y) if length > 1 else np.array([0.0])
    centered = y - float(np.mean(y))
    denom = float(np.dot(centered, centered))

    periodicity = 0.0
    if length >= 8 and denom > 1e-12:
        max_lag = min(length // 2, 256)
        autocorr = [
            float(np.dot(centered[:-lag], centered[lag:]) / denom)
            for lag in range(2, max_lag)
        ]
        periodicity = max(autocorr, default=0.0)

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_z = np.abs(values - median) / (1.4826 * mad + 1e-8)

    return {
        "length": length,
        "dimension": dims,
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "trend_slope": slope,
        "noise_proxy": float(np.std(diff)),
        "periodicity_proxy": periodicity,
        "anomaly_ratio_proxy": float(np.mean(robust_z > 3.5)),
    }


def _first_parameter_dtype(module: Any) -> Any:
    for parameter in module.parameters():
        return parameter.dtype
    raise ValueError("Cannot infer dtype from module with no parameters.")


def _maybe_load_lora_adapter(model: Any, encoder_path: Path) -> None:
    adapter_path = encoder_path / "lora_adapter"
    if not (adapter_path / "adapter_config.json").exists():
        return
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise ImportError(
            f"Selection embedding checkpoint includes a LoRA adapter at {adapter_path}, "
            "but `peft` is not installed. Install peft or use a checkpoint without lora_adapter."
        ) from exc

    model.model = PeftModel.from_pretrained(model.model, str(adapter_path))


def _compute_family_bonus(
    datasets: list[BenchmarkDataset],
    target_families: list[str],
    *,
    top_k: int = 3,
) -> np.ndarray:
    """Compute per-dataset bonus based on how many target families appear in top-k.

    Bonus ranges from 0.0 (no target family in top-k) to 1.0 (all top-k slots
    filled with target families).  It is normalised by ``top_k`` so the scale
    is comparable across different target-family set sizes.
    """
    if not target_families:
        return np.zeros(len(datasets), dtype=np.float32)

    target_set = {f.lower() for f in target_families}
    bonuses = np.zeros(len(datasets), dtype=np.float32)
    for i, ds in enumerate(datasets):
        ranked = ds.ranked_candidates()[:top_k]
        match_count = sum(
            1 for cand in ranked
            if candidate_family(cand.candidate_id).lower() in target_set
        )
        bonuses[i] = match_count / max(top_k, 1)
    return bonuses


def _mmr_select(
    scores: np.ndarray,
    embeddings: np.ndarray,
    *,
    top_k: int,
    lambda_: float = 0.7,
) -> list[int]:
    """Maximal Marginal Relevance selection.

    Iteratively picks the candidate that maximises
    ``lambda_ * relevance - (1 - lambda_) * max_similarity_to_selected``.
    """
    n = len(scores)
    if top_k >= n:
        return [i for i in range(n) if np.isfinite(scores[i])]

    # Normalise embeddings for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    norm_emb = embeddings / norms

    selected: list[int] = []
    candidates = set(int(i) for i in range(n) if np.isfinite(scores[i]) and scores[i] > -np.inf)

    # Normalise scores to [0, 1] for stable MMR weighting
    finite_scores = scores[np.isfinite(scores) & (scores > -np.inf)]
    if len(finite_scores) <= 1:
        s_min, s_max = 0.0, 1.0
    else:
        s_min, s_max = float(finite_scores.min()), float(finite_scores.max())
    score_range = max(s_max - s_min, 1e-8)
    norm_scores = (scores - s_min) / score_range
    norm_scores = np.clip(norm_scores, 0.0, 1.0)

    for _ in range(min(top_k, len(candidates))):
        best_idx = -1
        best_mmr = -np.inf
        for idx in candidates:
            relevance = float(norm_scores[idx])
            if selected:
                # max cosine similarity to any already-selected item
                sims = norm_emb[idx] @ norm_emb[selected].T
                diversity_penalty = float(np.max(sims))
            else:
                diversity_penalty = 0.0
            mmr = lambda_ * relevance - (1.0 - lambda_) * diversity_penalty
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        if best_idx < 0:
            break
        selected.append(best_idx)
        candidates.discard(best_idx)

    return selected


# =============================================================================
# Dual-encoder gate-fusion memory backend (selection_embedding_experiments)
# =============================================================================


class DualEncoderCaseMemory:
    """Nearest-neighbour memory using the dual-gate encoder from
    selection_embedding_experiments (TimesNet temporal + Qwen text + gate fusion).

    Parameters
    ----------
    datasets : list[BenchmarkDataset]
        Memory pool of historical datasets.
    checkpoint_path : str | Path
        Path to the ``checkpoint_best.pt`` file (or directory containing it).
    experiments_repo : str | Path | None
        Optional fallback repository used only when ``selection_embed`` is not
        installed. The installed package always takes precedence.
    text_model_name : str | None
        Optional local path or Hub ID overriding the checkpoint text model.
        Otherwise the experiment config's text_model setting is respected.
    config_path : str | Path | None
        Optional path to ``config.json`` for the experiment.  If *None*, the
        file next to the checkpoint is used.
    device : str
        Torch device string, e.g. ``"cuda:0"``.
    batch_size : int
        Encode batch size.
    projection_dim : int
        Final embedding dimension (must match the checkpoint).
    dtype : str
        ``"float16"`` / ``"bfloat16"`` / ``"float32"``.
    elite_mode : bool
        Whether to reduce memory to an elite subset.
    """

    def __init__(
        self,
        datasets: list[BenchmarkDataset],
        *,
        checkpoint_path: str | Path,
        experiments_repo: str | Path | None = None,
        config_path: str | Path | None = None,
        text_model_name: str | None = None,
        device: str = "cuda",
        batch_size: int = 8,
        projection_dim: int = 256,
        dtype: str = "bfloat16",
        elite_mode: bool = False,
        elite_top_fraction: float = 0.5,
        elite_min_count: int = 10,
        elite_diversity_weight: float = 0.3,
        elite_consolidate: bool = True,
        elite_consolidation_threshold: float = 0.92,
        skill_reranker: SkillReranker | None = None,
    ) -> None:
        self.datasets = list(datasets)
        self.checkpoint_path = Path(checkpoint_path)
        self.experiments_repo = Path(experiments_repo).expanduser() if experiments_repo is not None else None
        self.text_model_name = text_model_name
        self.device_name = device
        self.batch_size = batch_size
        self.projection_dim = projection_dim
        self.dtype = dtype
        self.elite_mode = elite_mode
        self.elite_info: dict[str, Any] | None = None
        self.base_rates = compute_base_rates(self.datasets)
        self.skill_reranker = skill_reranker
        self.elite_case_library: Any = None

        # Resolve config path
        if config_path is None:
            candidate = self.checkpoint_path
            if candidate.is_file():
                candidate = candidate.parent
            config_path = candidate / "config.json"
        self.config_path = Path(config_path)

        self.model = self._load_encoder()
        self.embeddings = self._encode_datasets(self.datasets)

        if elite_mode:
            self._apply_elite_mode(
                top_fraction=elite_top_fraction,
                min_count=elite_min_count,
                diversity_weight=elite_diversity_weight,
                consolidate=elite_consolidate,
                consolidation_threshold=elite_consolidation_threshold,
            )

    # ------------------------------------------------------------------
    # Public API (matches SelectionEmbeddingCaseMemory)
    # ------------------------------------------------------------------

    def search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
    ) -> list[RetrievedCase]:
        if not self.datasets:
            return []
        query_embedding = self._encode_datasets([query])[0]
        similarities = self.embeddings @ query_embedding
        order = np.argsort(-similarities)
        cases = []
        for index in order:
            dataset = self.datasets[int(index)]
            if exclude_dataset_id is not None and dataset.dataset_id == exclude_dataset_id:
                continue
            ranked = dataset.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=dataset.dataset_id,
                    file_name=dataset.file_name,
                    retrieval_score=float(similarities[int(index)]),
                    top_candidates=[c.candidate_id for c in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=dataset.meta_features,
                )
            )
            if len(cases) >= top_m:
                break
        if self.skill_reranker is not None:
            cases = self.skill_reranker.rerank(
                cases,
                query.meta_features,
                query.file_name,
            )
        return cases

    def guided_search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        guidance: dict | None = None,
        exclude_dataset_id: str | None = None,
        family_bonus_weight: float = 0.2,
        diversity_lambda: float = 0.7,
    ) -> list[RetrievedCase]:
        if not self.datasets:
            return []
        if not guidance:
            return self.search(query, top_m=top_m, exclude_dataset_id=exclude_dataset_id)

        query_embedding = self._encode_datasets([query])[0]
        similarities = self.embeddings @ query_embedding
        n_datasets = len(self.datasets)

        exclude_mask = np.zeros(n_datasets, dtype=bool)
        if exclude_dataset_id is not None:
            for i, ds in enumerate(self.datasets):
                if ds.dataset_id == exclude_dataset_id:
                    exclude_mask[i] = True
                    break

        priority = guidance.get("retrieval_priority", "similarity")
        target_families = guidance.get("target_families", []) or []
        num_more = int(guidance.get("num_more_cases") or top_m)
        actual_top_m = max(top_m, num_more)

        scores = similarities.copy()

        if priority == "contrastive" and self.elite_case_library is not None:
            return self._contrastive_search(
                query_embedding=query_embedding,
                top_m=actual_top_m,
                exclude_dataset_id=exclude_dataset_id,
                negative_ratio=float(guidance.get("negative_ratio", 0.25) or 0.25),
            )

        if priority == "family_biased" and target_families:
            bonus = _compute_family_bonus(self.datasets, target_families)
            scores = scores + family_bonus_weight * bonus

        scores[exclude_mask] = -np.inf

        if priority == "diversity":
            selected_indices = _mmr_select(
                scores, self.embeddings, top_k=actual_top_m, lambda_=diversity_lambda
            )
        else:
            order = np.argsort(-scores)
            selected_indices = [int(i) for i in order if not exclude_mask[int(i)]][:actual_top_m]

        cases = []
        for idx in selected_indices:
            dataset = self.datasets[int(idx)]
            ranked = dataset.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=dataset.dataset_id,
                    file_name=dataset.file_name,
                    retrieval_score=float(scores[int(idx)]),
                    top_candidates=[c.candidate_id for c in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=dataset.meta_features,
                )
            )
            if len(cases) >= actual_top_m:
                break
        if self.skill_reranker is not None:
            cases = self.skill_reranker.rerank(
                cases,
                query.meta_features,
                query.file_name,
            )
        return cases

    def aggregate_model_prior(
        self,
        cases: list[RetrievedCase],
        *,
        candidate_ids: set[str] | None = None,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        weights: dict[str, float] = {}
        for case in cases:
            weight = max(float(case.retrieval_score), 0.0)
            ranked = case.ranked_candidates
            total = max(len(ranked), 1)
            for candidate in ranked:
                if candidate_ids is not None and candidate.candidate_id not in candidate_ids:
                    continue
                rank_utility = max(0.0, (total - candidate.local_rank + 1.0) / total)
                metric_utility = float(candidate.metrics.get("vus_pr", 0.0))
                utility = 0.65 * rank_utility + 0.35 * metric_utility
                scores[candidate.candidate_id] = scores.get(candidate.candidate_id, 0.0) + weight * utility
                weights[candidate.candidate_id] = weights.get(candidate.candidate_id, 0.0) + weight
        return {
            cid: scores[cid] / max(weights[cid], 1e-8)
            for cid in scores
        }

    # ------------------------------------------------------------------
    # Model loading + encoding
    # ------------------------------------------------------------------

    def _load_encoder(self) -> Any:
        import json

        import torch

        # Prefer the packaged encoder, without requiring a historical checkout.
        # Only add an explicit fallback when the package itself is unavailable;
        # missing dependencies inside an installed package must remain visible.
        import importlib.util

        if importlib.util.find_spec("selection_embed") is None:
            if self.experiments_repo is None:
                raise ModuleNotFoundError(
                    "Install selection_embed or pass --experiments_repo with its source repository."
                )
            source_dir = self.experiments_repo / "src"
            if not (source_dir / "selection_embed").is_dir():
                raise FileNotFoundError(f"selection_embed source package not found: {source_dir}")
            if str(source_dir) not in sys.path:
                sys.path.insert(0, str(source_dir))

        # Resolve checkpoint file
        ckpt_file = self.checkpoint_path
        if ckpt_file.is_dir():
            ckpt_file = ckpt_file / "checkpoint_best.pt"
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

        # Load config
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        with open(self.config_path) as f:
            cfg = json.load(f)

        from selection_embed.models.dual_encoder import DualChannelEncoder

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(self.dtype)
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

        # Validate the container before constructing any pretrained base model.
        checkpoint = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Invalid encoder checkpoint {ckpt_file}: expected a dict.")
        trainable_state = checkpoint.get("trainable_state_dict")
        if not isinstance(trainable_state, dict) or not trainable_state:
            raise ValueError(
                f"Invalid encoder checkpoint {ckpt_file}: trainable_state_dict must be a nonempty dict."
            )

        # Build model
        model = DualChannelEncoder(
            temporal_model_name="timesnet",
            text_model_name=resolve_text_model(
                cfg.get("text_model") or cfg.get("text_model_name") or "Qwen/Qwen3.5-0.8B-Base",
                config_dir=self.config_path.parent,
                override=self.text_model_name,
            ),
            projection_dim=cfg.get("projection_dim", 256),
            temporal_dim=cfg.get("temporal_dim", 128),
            text_dim=cfg.get("text_dim", 128),
            fusion_mode=cfg.get("fusion_mode", "gate"),
            max_ts_length=cfg.get("max_ts_length", 1024),
            max_text_length=cfg.get("max_text_length", 256),
            use_lora=cfg.get("use_lora", True),
            lora_r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            temporal_d_model=cfg.get("temporal_d_model", 128),
            temporal_d_ff=cfg.get("temporal_d_ff", 256),
            temporal_num_layers=cfg.get("temporal_num_layers", 4),
            temporal_top_k=cfg.get("temporal_top_k", 3),
            text_pooling=cfg.get("text_pooling", "last"),
            meta_feature_dim=cfg.get("meta_feature_dim", 18),
        )

        # Frozen base weights need not be present in the checkpoint, but every
        # saved trainable tensor must match this exact encoder architecture.
        model_state = model.state_dict()
        errors = []
        # The trainer saves every requires_grad parameter. Missing one would
        # leave a randomly initialized trainable component in the released model.
        expected_trainable = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        missing_trainable = expected_trainable.difference(trainable_state)
        if missing_trainable:
            errors.append(f"missing trainable keys {sorted(missing_trainable)!r}")
        for name, param in trainable_state.items():
            if name not in model_state:
                errors.append(f"unexpected key {name!r}")
            elif not torch.is_tensor(param):
                errors.append(f"non-tensor value for {name!r}")
            elif param.shape != model_state[name].shape:
                errors.append(
                    f"shape mismatch for {name!r}: checkpoint {tuple(param.shape)}, "
                    f"model {tuple(model_state[name].shape)}"
                )
        if errors:
            raise ValueError(f"Incompatible encoder checkpoint {ckpt_file}: " + "; ".join(errors))

        updated_state = dict(model_state)
        updated_state.update(trainable_state)
        model.load_state_dict(updated_state, strict=True)
        model.eval()

        # Cast to target dtype
        model = model.to(device=torch.device(self.device_name), dtype=torch_dtype)

        print(f"[DualEncoderCaseMemory] Loaded dual-gate encoder "
              f"(fusion={cfg.get('fusion_mode')}, dim={cfg.get('projection_dim')}) "
              f"from {ckpt_file}")
        return model

    def _encode_datasets(self, datasets: list[BenchmarkDataset]) -> np.ndarray:
        if not datasets:
            return np.zeros((0, self.projection_dim), dtype=np.float32)

        import torch

        device = torch.device(self.device_name)
        # Infer model dtype from first parameter
        model_dtype = next(self.model.parameters()).dtype
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(datasets), self.batch_size):
                batch = datasets[start : start + self.batch_size]
                encoded = self._encode_batch_with_dtype(batch, device, model_dtype)
                embeddings.append(encoded.detach().cpu().float().numpy())
        return np.concatenate(embeddings, axis=0)

    def _encode_batch_with_dtype(
        self, batch: list[BenchmarkDataset], device: Any, model_dtype: Any
    ) -> Any:
        """Encode a batch while casting floating inputs to model dtype."""
        from selection_embed.data.dataset import (
            prepare_temporal_batch,
            prepare_text_batch,
            prepare_stat_features_batch,
        )

        # Prepare temporal input and cast to model dtype
        ts_batch = prepare_temporal_batch(
            batch, max_length=self.model.max_ts_length, device=device
        ).to(dtype=model_dtype)

        # Prepare text input (token IDs are long, no cast needed)
        text_batch = prepare_text_batch(
            batch,
            self.model.text_encoder.tokenizer,
            max_length=self.model.max_text_length,
            device=device,
        )

        # Prepare meta features for gate
        if self.model.fusion_mode == "gate":
            meta_batch = prepare_stat_features_batch(batch, device=device).to(dtype=model_dtype)
        else:
            meta_batch = None

        return self.model(
            time_series=ts_batch,
            input_ids=text_batch["input_ids"],
            attention_mask=text_batch["attention_mask"],
            meta_features=meta_batch,
        )

    # ------------------------------------------------------------------
    # Contrastive / elite helpers (mirror SelectionEmbeddingCaseMemory)
    # ------------------------------------------------------------------

    def _contrastive_search(
        self,
        *,
        query_embedding: np.ndarray,
        top_m: int,
        exclude_dataset_id: str | None,
        negative_ratio: float = 0.25,
    ) -> list[RetrievedCase]:
        from .elite_memory import EliteCaseLibrary

        if self.elite_case_library is None:
            self.elite_case_library = EliteCaseLibrary(
                self.datasets,
                self.embeddings,
                positive_ratio=0.3,
                negative_ratio=0.3,
            )

        neg_count = max(1, int(top_m * negative_ratio))
        pos_count = top_m - neg_count

        top_indices, neg_indices = self.elite_case_library.search_with_negatives(
            query_embedding,
            top_m=pos_count,
            negative_count=neg_count,
            exclude_dataset_id=exclude_dataset_id,
        )

        cases = []
        for idx in top_indices:
            ds = self.datasets[int(idx)]
            ranked = ds.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=ds.dataset_id,
                    file_name=ds.file_name,
                    retrieval_score=float(self.embeddings[idx] @ query_embedding),
                    top_candidates=[c.candidate_id for c in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=ds.meta_features,
                )
            )
        for idx in neg_indices:
            ds = self.datasets[int(idx)]
            ranked = ds.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=ds.dataset_id,
                    file_name=ds.file_name,
                    retrieval_score=-1.0,
                    top_candidates=[c.candidate_id for c in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=ds.meta_features,
                )
            )
        return cases

    def _apply_elite_mode(
        self,
        *,
        top_fraction: float = 0.5,
        min_count: int = 10,
        diversity_weight: float = 0.3,
        consolidate: bool = True,
        consolidation_threshold: float = 0.92,
    ) -> None:
        elite_datasets, elite_embeddings, info = build_elite_memory(
            self,
            top_fraction=top_fraction,
            min_elite_count=min_count,
            diversity_weight=diversity_weight,
            consolidate=consolidate,
            consolidation_threshold=consolidation_threshold,
        )
        self.datasets = elite_datasets
        self.embeddings = elite_embeddings
        self.base_rates = compute_base_rates(self.datasets)
        self.elite_info = info

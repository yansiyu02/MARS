#!/usr/bin/env python3
"""Build the selection-similarity equal-weight ablation dataset."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, asset_path

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np


CHATTS_ROOT = Path(str(asset_path('ChatTS')))
BENCHMARK = Path(str(asset_path('data/lm_training_data.jsonl')))
ORIGINAL_DATASETS = Path(
    str(asset_path('selection_embedding_data/datasets.jsonl'))
)
OUTPUT = Path(
    str(PROJECT_ROOT / 'reviewer_experiments/q2_design/data/selection_similarity_equal')
)
sys.path.insert(0, str(CHATTS_ROOT))

from chatts.selection_embedding import data as selection_data  # noqa: E402


def equal_weight_selection_similarity(
    a: selection_data.BenchmarkDataset,
    b: selection_data.BenchmarkDataset,
    top_k: int = 3,
) -> float:
    """Use 1/3 for top overlap, rank similarity, and family overlap."""
    top_a = set(a.top_candidates(top_k))
    top_b = set(b.top_candidates(top_k))
    union = top_a | top_b
    top_overlap = len(top_a & top_b) / len(union) if union else 0.0

    common = sorted(set(a.candidates) & set(b.candidates))
    rank_similarity = 0.0
    if common:
        ranks_a = [a.candidates[candidate].local_rank for candidate in common]
        ranks_b = [b.candidates[candidate].local_rank for candidate in common]
        a_arr = np.asarray(ranks_a, dtype=np.float64)
        b_arr = np.asarray(ranks_b, dtype=np.float64)
        if np.std(a_arr) > 1e-12 and np.std(b_arr) > 1e-12:
            rank_similarity = (float(np.corrcoef(a_arr, b_arr)[0, 1]) + 1.0) / 2.0

    family_a = {
        selection_data.detector_family(item.model_name)
        for item in a.ranked_candidates()[:top_k]
    }
    family_b = {
        selection_data.detector_family(item.model_name)
        for item in b.ranked_candidates()[:top_k]
    }
    family_union = family_a | family_b
    family_overlap = (
        len(family_a & family_b) / len(family_union) if family_union else 0.0
    )
    return (top_overlap + rank_similarity + family_overlap) / 3.0


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing data: {OUTPUT}")
    selection_data.selection_similarity = equal_weight_selection_similarity
    args = argparse.Namespace(
        benchmark=str(BENCHMARK),
        output_dir=str(OUTPUT),
        mode="triplet",
        top_k=5,
        positives_per_query=16,
        negatives_per_positive=2,
        positive_threshold=0.20,
        negative_threshold=0.20,
        hard_negative_profile_threshold=0.45,
        candidate_pool_size=512,
        seed=13,
        similarity_mode="selection",
        transfer_metric="vus_pr",
        list_size=8,
        hard_negative_ratio=0.6,
    )
    selection_data.build_selection_files(args)
    # Freeze the model inputs to the historical dataset serialization. Only
    # the mined triplets are allowed to differ in this one-factor ablation.
    shutil.copyfile(ORIGINAL_DATASETS, OUTPUT / "datasets.jsonl")


if __name__ == "__main__":
    main()

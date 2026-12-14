"""Parent-side independent checks; do not import the preparation implementation."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import RUNTIME_ROOT
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(RUNTIME_ROOT))
from selection_embed.training.trainer import load_benchmark_datasets, split_datasets
from selection_embed.data.features import extract_statistical_features, STAT_FEATURE_KEYS


def main():
    manifest = json.loads((ROOT / 'preparation_manifest.json').read_text())
    datasets = load_benchmark_datasets(ROOT / 'data/datasets.jsonl')
    ids = [d.dataset_id for d in datasets]
    index = {d: i for i, d in enumerate(ids)}
    files = [d.file_name for d in datasets]
    features = []
    for d in datasets:
        values = extract_statistical_features(d.time_series)
        features.append([values[k] for k in STAT_FEATURE_KEYS])
    features = np.asarray(features, dtype=np.float64)
    for key in ['length', 'dominant_period']:
        col = list(STAT_FEATURE_KEYS).index(key)
        features[:, col] = np.log1p(features[:, col])
    assert np.array_equal(features, np.load(ROOT / 'data/statistical_transformed_features.npy'))
    original_lines = (ROOT / 'data/triplets_preference.jsonl').read_bytes().splitlines(keepends=True)
    originals = [json.loads(line) for line in original_lines]
    report = {'status': 'passed', 'raw_feature_rows_recomputed': len(datasets), 'seeds': {}}
    for seed in [42, 43, 44]:
        split = json.loads((ROOT / f'splits/seed{seed}.json').read_text())
        groups = split_datasets(datasets, train_frac=.7, val_frac=.15, seed=seed)
        for key, group in zip(['train', 'validation', 'internal_test'], groups):
            assert [d.dataset_id for d in group] == split[key]
        train = split['train']
        train_set = set(train)
        rows = [index[d] for d in train]
        mean = features[rows].mean(axis=0)
        std = features[rows].std(axis=0)
        constant = np.ptp(features[rows], axis=0) == 0
        scaler = json.loads((ROOT / f'scalers/seed{seed}.json').read_text())
        np.testing.assert_array_equal(mean, scaler['train_mean'])
        np.testing.assert_array_equal(std, scaler['train_std_ddof0'])
        np.testing.assert_array_equal(constant, scaler['zero_variance_columns'])
        z = (features - mean) / np.where(constant, 1, std)
        z[:, constant] = 0
        lines = (ROOT / f'data/triplets_statistical_seed{seed}.jsonl').read_bytes().splitlines(keepends=True)
        assert len(lines) == len(original_lines) == 110496
        count = 0
        min_gap = float('inf')
        for i, (before, line) in enumerate(zip(originals, lines)):
            after = json.loads(line)
            old_mask = all(before[k] in train_set for k in ['query_id', 'positive_id', 'negative_id'])
            new_mask = all(after[k] in train_set for k in ['query_id', 'positive_id', 'negative_id'])
            assert old_mask == new_mask
            assert before['query_id'] == after['query_id']
            if not old_mask:
                assert original_lines[i] == line
                continue
            count += 1
            q, p, n = [index[after[k]] for k in ['query_id', 'positive_id', 'negative_id']]
            assert p != n and files[q] != files[p] and files[q] != files[n]
            dp, dn = np.linalg.norm(z[q] - z[p]), np.linalg.norm(z[q] - z[n])
            assert dp < dn
            min_gap = min(min_gap, dn - dp)
        a, b = [manifest['runs'][f'{condition}_seed{seed}'] for condition in ['preference', 'statistical']]
        assert a['expected'] == b['expected']
        assert count == a['expected']['filtered_triplets']
        batches = count // 8
        assert batches * 5 == a['expected']['global_batch_steps_5epochs']
        assert ((batches + 1) // 2) * 5 == a['expected']['optimizer_updates_5epochs']
        ca, cb = [json.loads(Path(x['config_path']).read_text()) for x in [a, b]]
        assert {k for k in ca if ca[k] != cb[k]} == {'triplets_file', 'output_dir'}
        report['seeds'][str(seed)] = {'all_positions_checked': len(lines), 'effective_relations_checked': count, 'minimum_distance_gap': min_gap, 'batch_steps': batches * 5, 'optimizer_updates': ((batches + 1) // 2) * 5}
    (ROOT / 'parent_label_check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

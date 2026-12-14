# MARS: A Memory-Augmented Reflective Agentic Framework for Time Series Anomaly Detection Model Selection

Official implementation for the **AAAI 2027** paper:
> **MARS: A Memory-Augmented Reflective Agentic Framework for Time Series Anomaly Detection Model Selection**
> Siyu Yan, Jintao Yang, Xingjian Wu, Xiangfei Qiu, Jilin Hu, Yang Shu, Chenjuan Guo*
> East China Normal University

---

## Overview

**MARS** (**M**emory-**A**ugmented **R**eflective **S**election) selects time series anomaly detection (TSAD) model–hyperparameter configurations **without executing candidate detectors on the target series**. It operates in two stages:

1. **Stage 1 — Selection Memory Retrieval (`src/selection_embed/`)**:
   A trainable dual-gate encoder fuses a TimesNet-inspired temporal branch and a LoRA-adapted text encoder (`Qwen3.5-0.8B-Base`) modulated by 18 instance-level statistical features, trained with a configuration-preference InfoNCE objective so retrieval aligns with detector preference rather than raw data similarity.
2. **Stage 2 — Reflective Refinement Loop (`src/agentic_model_selection/`)**:
   An offline-calibrated statistical curator reorders the retrieved evaluations, and an iterative loop alternates between a frozen text-based selection reasoner (`Qwen3.5-9B`) and a frozen time-series selection reviewer (`ChatTS-8B`) that directly inspects the raw target series to accept or revise rankings.

> **Scope note:** This release provides the full univariate MARS pipeline (dual-gate encoder training/evaluation, memory retrieval, curator reranking, reflective reasoner–reviewer loop, offline CPU mock demo, and analysis/ablation scripts). Model weights, benchmark JSONL files, and the external ChatTS repository are not bundled; see [docs/REAL_RUNTIME.md](docs/REAL_RUNTIME.md) and [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

---

## Repository Structure

```text
.
├── src/
│   ├── agentic_ts_model_selection/   # Unified CLI (mars-ts), config validation, preflight checks
│   ├── agentic_model_selection/      # Stage 2: memory retrieval, curator, reasoner, reviewer, evaluation
│   └── selection_embed/              # Stage 1: dual-gate encoder, temporal/text branches, InfoNCE trainer
├── scripts/
│   ├── train.py                      # Stage 1 dual-gate encoder training entry point
│   ├── eval.py                       # Stage 1 retrieval evaluation entry point
│   ├── bootstrap.sh                  # Environment setup helper
│   ├── run_demo.sh                   # One-command offline CPU demo
│   └── package_source.py             # Source release packager
├── configs/
│   ├── demo.json                     # Offline CPU mock demo configuration
│   └── dual_encoder.json             # Real univariate evaluation template
├── examples/                         # Synthetic query/memory JSONL samples for offline verification
├── reviewer_experiments/             # Controlled diagnostic, ablation, and sensitivity scripts
├── rerun/                            # Trace scoring, round analysis, and controlled rerun utilities
├── docs/                             # Data schema, runtime assets, and portability guides
├── tests/                            # Unit and integration tests
├── LICENSE                           # MIT License
└── pyproject.toml                    # Package metadata and optional dependency groups
```

---

## Quickstart (Offline CPU Demo)

Requires Python >= 3.10. The demo runs the full Stage 2 reasoner–reviewer evaluation loop end-to-end on synthetic data with deterministic mock agents (no GPU, weights, or network required):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/mars-ts demo --output outputs/demo
```

Or run directly in an existing NumPy environment:

```bash
bash scripts/run_demo.sh --output outputs/demo
```

Outputs are written to `outputs/demo/evaluation/`:
- `records.jsonl`: Per-query top-5 rankings, verification trace, and reflective loop decisions.
- `summary.json`: Aggregated evaluation statistics.
- `portable_run_manifest.json`: Recorded configuration, preflight checks, and execution status.

---

## CLI Usage

Once installed, `mars-ts` can be invoked from any directory:

```bash
mars-ts --help
mars-ts init --directory /path/to/workspace
mars-ts doctor --config /path/to/workspace/configs/demo.json
mars-ts evaluate --config /path/to/workspace/configs/demo.json
```

- `doctor`: Read-only preflight check (exit code `0` if ready, `2` if missing assets/dependencies).
- `evaluate --dry-run`: Prints the resolved command and preflight checks without loading models or writing outputs.
- `evaluate`: Runs the evaluation pipeline after preflight checks pass.

---

## Real Univariate Training & Evaluation

### 1. Install Optional Dependencies

```bash
# Stage 1 encoder inference
.venv/bin/python -m pip install '.[encoder]'

# Stage 1 encoder training
.venv/bin/python -m pip install '.[train]'

# Stage 2 vLLM serving (verify CUDA / Transformers / vLLM compatibility for Qwen3.5 and ChatTS)
.venv/bin/python -m pip install '.[encoder,vllm]'
```

### 2. Prepare Local Assets

Place local model weights, trained encoder checkpoints, benchmark JSONL files, and the ChatTS repository under `assets/` (or point `configs/dual_encoder.json` to custom paths):

```text
assets/
├── data/
│   ├── lm_training_data.jsonl        # Historical evaluation memory records
│   └── lm_evaluation_data.jsonl      # Disjoint test benchmark queries
├── models/
│   ├── Qwen3.5-0.8B-Base/            # Stage 1 text encoder backbone
│   ├── Qwen3.5-9B/                   # Stage 2 frozen selection reasoner
│   └── ChatTS-8B/                    # Stage 2 frozen time-series reviewer
├── encoders/selection_embedding_ckpt/dual_gate_loss_lambda_0.7/
│   ├── checkpoint_best.pt
│   └── config.json
└── ChatTS/
    └── chatts/vllm/chatts_vllm.py
```

See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) and [docs/REAL_RUNTIME.md](docs/REAL_RUNTIME.md) for full details.

### 3. Train Stage 1 Dual-Gate Encoder

```bash
python scripts/train.py \
  --model_type dual \
  --data_dir assets/encoders/selection_embedding_ckpt/data \
  --text_model assets/models/Qwen3.5-0.8B-Base \
  --output_dir outputs/dual_gate_encoder
```

### 4. Run Preflight & Evaluation

```bash
mars-ts doctor --config configs/dual_encoder.json --check-gpu
mars-ts evaluate --config configs/dual_encoder.json --dry-run
mars-ts evaluate --config configs/dual_encoder.json
```

---

## Testing

```bash
python -m pip install '.[dev]'
python -m pytest
python -m unittest discover -s reviewer_experiments/reference_scale -p 'test_*.py'
python -m unittest discover -s reviewer_experiments/paired_supervision -p 'test_prepare_data.py'
```

---

## License

This project is released under the [MIT License](LICENSE). External models (`Qwen3.5`, `ChatTS`) and public TSAD benchmark datasets remain subject to their respective original licenses.

## Citation

If you find this repository helpful, please cite our paper:

```bibtex
@inproceedings{yan2027mars,
  title     = {{MARS}: A Memory-Augmented Reflective Agentic Framework for Time Series Anomaly Detection Model Selection},
  author    = {Yan, Siyu and Yang, Jintao and Wu, Xingjian and Qiu, Xiangfei and Hu, Jilin and Shu, Yang and Guo, Chenjuan},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

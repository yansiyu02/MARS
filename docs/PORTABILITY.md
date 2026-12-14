# Auxiliary script portability and evidence boundaries

The auxiliary scripts now import the active runtime from `src/agentic_model_selection`
and `src/selection_embed`. Encoder training and evaluation entry scripts live under
`scripts/`. Neither directory is selected from an external mounted checkout.

## Paths

| Setting | Default | Purpose |
| --- | --- | --- |
| `MARS_PROJECT_ROOT` | This project checkout | WORK/STRICT, audit files, run outputs |
| `MARS_DATA_DIR` | `<project>/assets/data` | Benchmark JSONL files |
| `MARS_MODEL_DIR` | `<project>/assets/models` | Local Qwen/ChatTS model directories |
| `MARS_ENCODER_DIR` | `<project>/assets/encoders/selection_embedding_ckpt` | Encoder configs/checkpoints and `data/` pairing inputs |
| `MARS_CHATTS_REPO` | `<project>/assets/ChatTS` | External ChatTS repository |
| `MARS_RESULTS_DIR` | `<project>/outputs` | Explicit historical result inputs |
| `MARS_PYTHON` | `python3` | Interpreter used by `env/run.sh` |

`MARS_PROJECT_ROOT` does **not** redirect runtime source imports: they always
come from this checkout. Per-experiment explicit CLI arguments and supplied audit
configuration can impose additional requirements. No files or models are fetched.
`env/run.sh` supplies local import paths and defaults Hugging Face to offline mode;
it does not install dependencies or launch a queue.

### Legacy-only encoder subdirectories

The helper and installed CLI share the same encoder root. The auxiliary legacy
experiments additionally retain explicit historical subdirectories:

* `selection_embedding_data/datasets.jsonl` maps to `<encoder-root>/data/datasets.jsonl`.
* `selection_embedding_experiments/checkpoints/<experiment>/checkpoint_best.pt`
  maps to `<encoder-root>/checkpoints/<experiment>/checkpoint_best.pt`.
* The unified installed CLI uses `<encoder-root>/dual_gate_loss_lambda_0.7/checkpoint_best.pt`
  as its default, **without** the legacy `checkpoints/` prefix.

These are deliberately different per-experiment relative paths, not different
`MARS_ENCODER_DIR` roots. Supply the real matching legacy config/checkpoint or use
an explicit CLI path. This portability work does not synthesize or relocate
missing model assets.

## Audit and execution policy

Historical launchers still require the real mapped CLI, source hashes, asset
hashes, validation manifests, and/or prepared-data records they originally
checked. These files are **not bundled or reconstructed**. Missing audit inputs
raise an error identifying the required file and the environment overrides.
Source hashes may intentionally fail against the installed, portability-adjusted
runtime. Passing a newly authored configuration would not prove restoration of
historical settings or historical numerical equivalence. Launcher manifests label
the runtime layout and evidence limitation, and the old commit is only a
`historical_reference_commit`.

No `prepare-audit` command is supplied: generating replacement historical hash
records would undermine the existing launchers' evidence checks. Operators must
supply and review genuine inputs or separately design a new experiment.

Queue, GPU/model inference, training, and real-model diagnostic entry points
require **explicit** `MARS_ALLOW_EXECUTION=1`. This is an opt-in gate, not permission
to ignore missing assets, hashes, validation, or other original constraints.
The real-model saved-tensor diagnostic (`paired_supervision/test_saved_tensors_offload.py`)
is a standalone asset-dependent program, not part of the lightweight suite.

## Legacy-only boundary

`rerun/historical_launcher.py`, the reviewer Q2/Q7 queues and training wrappers,
and audit-dependent retrieval controls remain **legacy auxiliary workflows**.
Path portability does not turn them into a supported unified-CLI experiment or
restore their missing audit/validation artifacts. Their original GPU allocation,
fixed benchmark/population, numerical-hash and overwrite constraints remain.
In particular, original source-audit hashes can disagree with this installed,
portability-adjusted runtime: that is a blocker for historical replay, not a
reason to regenerate evidence. Use the installed CLI for a separately specified
new experiment; keep genuinely historical records read-only.

The standalone paired-data preparation emits new configuration files and its
manifest labels them `newly_generated_not_historical_evidence`. It is not a
historical audit recovery tool.

## Lightweight validation

From the project root:

```bash
python -m unittest discover -s rerun -v
python -m unittest discover -s reviewer_experiments/reference_scale -v
python -m unittest discover -s reviewer_experiments/paired_supervision -p test_prepare_data.py -v
```

The rerun suite uses the installed source layout for its AST and aggregation
contracts. Its real 1452-record historical regression is skipped unless
`MARS_TEST_EXTERNAL_ASSETS=1` is explicitly set and the historical benchmark and
result records are supplied. This test does not generate results.

The toy training-observer test remains a separate CPU trainer-control-flow test;
it is not needed for the lightweight portability checks above. Real model,
training, GPU execution, historical audit equivalence, and external result
statistics have not been validated by the portability work.

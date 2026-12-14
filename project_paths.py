"""Paths for source-tree auxiliary scripts (no downloads or asset discovery).

MARS_PROJECT_ROOT relocates outputs/configuration; source imports remain anchored
at this checkout. External assets are supplied by the user, never recovered
historical evidence. Environment overrides are evaluated at import time.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

SOURCE_PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get('MARS_PROJECT_ROOT', SOURCE_PROJECT_ROOT)).expanduser().resolve()
RUNTIME_ROOT = SOURCE_PROJECT_ROOT / 'src'
ENCODER_SOURCE = SOURCE_PROJECT_ROOT
ASSET_ROOT = PROJECT_ROOT / 'assets'
DATA_DIR = Path(os.environ.get('MARS_DATA_DIR', ASSET_ROOT / 'data')).expanduser().resolve()
MODEL_DIR = Path(os.environ.get('MARS_MODEL_DIR', ASSET_ROOT / 'models')).expanduser().resolve()
ENCODER_DIR = Path(os.environ.get('MARS_ENCODER_DIR', ASSET_ROOT / 'encoders/selection_embedding_ckpt')).expanduser().resolve()
CHATTS_REPO = Path(os.environ.get('MARS_CHATTS_REPO', ASSET_ROOT / 'ChatTS')).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get('MARS_RESULTS_DIR', PROJECT_ROOT / 'outputs')).expanduser().resolve()


def asset_path(relative: str) -> Path:
    """Resolve asset families used by the historical auxiliary experiments."""
    parts = Path(relative).parts
    if not parts:
        return ASSET_ROOT
    family, *tail = parts
    roots = {'data': DATA_DIR, 'models': MODEL_DIR, 'ChatTS': CHATTS_REPO,
             'selection_embedding_data': ENCODER_DIR / 'data',
             'selection_embedding_experiments': ENCODER_DIR,
             'selection_embedding_ckpt': ENCODER_DIR,
             'outputs': RESULTS_DIR, 'AgenticSelection': PROJECT_ROOT}
    if family == 'AgenticSelection' and tail and tail[0] == 'outputs':
        return RESULTS_DIR.joinpath(*tail[1:])
    return roots.get(family, ASSET_ROOT / family).joinpath(*tail)


def runtime_file(relative: str) -> Path:
    """Map externally supplied source-audit entries to this checkout's layout."""
    if relative.startswith('encoder_c553813/src/'):
        return RUNTIME_ROOT / relative[len('encoder_c553813/src/'):]
    if relative.startswith('encoder_c553813/'):
        return ENCODER_SOURCE / relative[len('encoder_c553813/'):]
    return RUNTIME_ROOT / relative


def require_file(path: str | Path, purpose: str = 'input') -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing {purpose}: {path}. Supply the real input explicitly or set '
            'MARS_PROJECT_ROOT/MARS_DATA_DIR/MARS_MODEL_DIR/MARS_ENCODER_DIR/'
            'MARS_RESULTS_DIR. Historical audit evidence is not bundled or reconstructed.')
    return path


def read_audit(path: str | Path):
    return json.loads(require_file(path, 'audit configuration (not bundled historical evidence)').read_text())


def require_execution_opt_in():
    """Queue/training launchers require deliberate operator opt-in."""
    if os.environ.get('MARS_ALLOW_EXECUTION') != '1':
        raise RuntimeError('Execution disabled by default. Inspect inputs and audit configuration first; '
                           'set MARS_ALLOW_EXECUTION=1 only to explicitly enable GPU/queue/training execution.')

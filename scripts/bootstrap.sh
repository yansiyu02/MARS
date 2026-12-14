#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
if "$PYTHON" -m venv "$ROOT/.venv"; then
  "$ROOT/.venv/bin/python" -m pip install "$ROOT${MARS_INSTALL_EXTRAS:+[$MARS_INSTALL_EXTRAS]}"
else
  # Minimal Debian images may omit ensurepip; use the existing host pip without
  # touching system packages. `pip --python` requires pip >=22.3.
  "$PYTHON" -m venv --without-pip "$ROOT/.venv"
  "$PYTHON" -m pip --python "$ROOT/.venv/bin/python" install "$ROOT${MARS_INSTALL_EXTRAS:+[$MARS_INSTALL_EXTRAS]}"
fi
printf '\nInstalled. Run:\n  %s/.venv/bin/mars-ts demo --output %s/outputs/demo\n' "$ROOT" "$ROOT"

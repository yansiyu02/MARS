#!/usr/bin/env python3
"""Build a source-only tarball with a content manifest; exclude assets and secrets."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_TOP = {"src", "configs", "examples", "tests", "rerun", "reviewer_experiments", "docs", "scripts"}
ALLOWED_SUFFIX = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".toml", ".in"}
EXCLUDE = {".git", "__pycache__", ".venv", ".pytest_cache", "test_tmp", "outputs", "results", "runs", "checkpoints", "cache", "dist", "build"}
ROOT_FILES = {"README.md", "LICENSE", "pyproject.toml", "requirements.txt", "MANIFEST.in", "project_paths.py", ".gitignore"}


def source_files(root: Path):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in EXCLUDE or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if str(relative) in ROOT_FILES or str(relative) == "env/run.sh":
            yield path
        elif relative.parts[0] in ALLOWED_TOP and (path.suffix in ALLOWED_SUFFIX or path.name == "SOURCE_COMMIT"):
            yield path


def check_sensitive_files(files: list[Path]) -> None:
    """Fail on common credential files/keys; a heuristic, not a security guarantee."""
    private_key = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
    literal_token = re.compile(r'''(?i)["']?(?:api_key|access_token|secret_key)["']?\s*[:=]\s*["']([A-Za-z0-9_-]{20,})["']''')
    sensitive_names = {"credentials.json", "secrets.json", "api_key.txt", "password.txt", "private_key.txt"}
    for path in files:
        text = path.read_text(encoding="utf-8")
        if path.name.lower() in sensitive_names or private_key.search(text) or literal_token.search(text):
            raise ValueError(f"Possible sensitive content; review before packaging: {path}")


def build(output: Path) -> dict:
    files = list(source_files(ROOT))
    check_sensitive_files(files)
    manifest = {"package": "agentic-ts-model-selection", "version": "0.2.0", "format": "source-only",
                "excludes": "Private assets, models, results, caches, environments and Git metadata; common credentials are checked heuristically, not guaranteed absent",
                "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Will not overwrite archive: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname="agentic_ts_model_selection/" + str(path.relative_to(ROOT)), recursive=False)
        payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo("agentic_ts_model_selection/PACKAGE_MANIFEST.json")
        info.size = len(payload)
        info.mode = 0o644
        archive.addfile(info, io.BytesIO(payload))
    summary = {"archive": str(output), "files": len(files), "bytes": output.stat().st_size,
               "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/agentic_ts_model_selection-0.2.0-source.tar.gz")
    build(parser.parse_args().output)

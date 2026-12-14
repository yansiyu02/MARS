#!/usr/bin/env python3
"""Minimal credential/model/thinking compatibility probe without logging secrets."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import require_execution_opt_in

import argparse
import datetime as dt
import json
import urllib.request
from pathlib import Path


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    args = parser.parse_args()
    key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("API key file is empty")
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": 'Return exactly {"ok":true}.'},
        ],
        "temperature": 0,
        "max_tokens": 128,
        "thinking": {"type": "enabled"},
    }
    request = urllib.request.Request(
        args.api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read().decode())
    choice = data["choices"][0]
    message = choice["message"]
    result = {
        "time": dt.datetime.now().astimezone().isoformat(),
        "requested_model": args.model,
        "response_model": data.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "content_nonempty": bool(message.get("content")),
        "reasoning_content_nonempty": bool(message.get("reasoning_content")),
        "usage": data.get("usage", {}),
        "status": "pass",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

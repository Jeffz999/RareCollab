"""Shared LLM client with optional record/replay.

Set ``RARECOLLAB_LLM_RECORD=<dir>`` to save every response, or
``RARECOLLAB_LLM_REPLAY=<dir>`` to serve saved responses without HTTP.
"""

import hashlib
import json
import os
import threading
from pathlib import Path

import requests

_SESSION = requests.Session()
_LOCK = threading.Lock()
_REPLAY_COUNTS: dict[str, int] = {}


def _reset_replay() -> None:
    with _LOCK:
        _REPLAY_COUNTS.clear()


def generate(prompt: str, llm_config: dict, *, json_mode: bool = True, timeout: int = 600) -> str:
    """One completion; returns text stripped. One HTTP call, no retries (callers own retries)."""
    record_dir = os.environ.get("RARECOLLAB_LLM_RECORD")
    replay_dir = os.environ.get("RARECOLLAB_LLM_REPLAY")
    if record_dir and replay_dir:
        raise RuntimeError("Set only one of RARECOLLAB_LLM_RECORD and RARECOLLAB_LLM_REPLAY")

    model_name = llm_config["model_name"]
    temperature = float(llm_config["temperature"])
    key = hashlib.sha256(
        json.dumps(
            {
                "model": model_name,
                "prompt": prompt,
                "temperature": temperature,
                "json_mode": json_mode,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    if replay_dir:
        with _LOCK:
            n = _REPLAY_COUNTS.get(key, 0)
            _REPLAY_COUNTS[key] = n + 1
        path = Path(replay_dir) / f"{key}.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        if n >= len(lines):
            raise RuntimeError(f"No LLM recording for key {key} (call #{n}) in {replay_dir}")
        return json.loads(lines[n])["response"]

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": False,
        **({"response_format": {"type": "json_object"}} if json_mode else {}),
    }
    r = _SESSION.post(
        f"{llm_config['base_url'].rstrip('/')}/v1/chat/completions", json=payload, timeout=timeout
    )
    r.raise_for_status()
    text = (r.json()["choices"][0]["message"]["content"] or "").strip()
    # Guard for a chat template that leaves reasoning inline in content.
    if text.startswith("<think>") and "</think>" in text:
        text = text.split("</think>", 1)[1].strip()

    if record_dir:
        out = Path(record_dir)
        out.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {
                "model": model_name,
                "prompt": prompt,
                "temperature": temperature,
                "json_mode": json_mode,
                "response": text,
            }
        )
        with _LOCK, open(out / f"{key}.jsonl", "a") as fh:
            fh.write(line + "\n")
    return text

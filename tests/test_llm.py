import importlib.util
import json
from pathlib import Path

import pytest

# Load the module by path: `import RareCollab` pulls in every agent and its heavy deps.
_SPEC = importlib.util.spec_from_file_location(
    "_llm", Path(__file__).parents[1] / "src/RareCollab/_lib/_llm.py"
)
_llm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_llm)

CFG = {"model_name": "m", "ollama_url": "http://x/", "temperature": 0.2}


class _Resp:
    def __init__(self, text):
        self._text = text

    def raise_for_status(self):
        pass

    def json(self):
        return {"response": f"  {self._text}  "}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("RARECOLLAB_LLM_RECORD", raising=False)
    monkeypatch.delenv("RARECOLLAB_LLM_REPLAY", raising=False)
    _llm._reset_replay()
    yield
    _llm._reset_replay()


def _serve(monkeypatch, texts):
    it = iter(texts)
    monkeypatch.setattr(_llm._SESSION, "post", lambda *a, **k: _Resp(next(it)))


def _forbid_post(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("post called during replay")

    monkeypatch.setattr(_llm._SESSION, "post", boom)


def test_record_writes_all_fields(monkeypatch, tmp_path):
    rec = tmp_path / "rec"
    monkeypatch.setenv("RARECOLLAB_LLM_RECORD", str(rec))
    _serve(monkeypatch, ["hello"])
    assert _llm.generate("p", CFG) == "hello"
    files = list(rec.glob("*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "model": "m",
        "prompt": "p",
        "temperature": 0.2,
        "json_mode": True,
        "response": "hello",
    }


def test_replay_returns_in_order_without_http(monkeypatch, tmp_path):
    monkeypatch.setenv("RARECOLLAB_LLM_RECORD", str(tmp_path))
    _serve(monkeypatch, ["a", "b", "c"])
    for _ in range(3):
        _llm.generate("p", CFG)
    monkeypatch.delenv("RARECOLLAB_LLM_RECORD")
    monkeypatch.setenv("RARECOLLAB_LLM_REPLAY", str(tmp_path))
    _forbid_post(monkeypatch)
    assert [_llm.generate("p", CFG) for _ in range(3)] == ["a", "b", "c"]


def test_replay_unknown_key_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("RARECOLLAB_LLM_REPLAY", str(tmp_path))
    _forbid_post(monkeypatch)
    with pytest.raises(RuntimeError, match="No LLM recording for key"):
        _llm.generate("unseen", CFG)


def test_both_env_vars_raise(monkeypatch, tmp_path):
    monkeypatch.setenv("RARECOLLAB_LLM_RECORD", str(tmp_path))
    monkeypatch.setenv("RARECOLLAB_LLM_REPLAY", str(tmp_path))
    with pytest.raises(RuntimeError, match="Set only one"):
        _llm.generate("p", CFG)


def test_json_mode_changes_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RARECOLLAB_LLM_RECORD", str(tmp_path))
    _serve(monkeypatch, ["x", "y"])
    _llm.generate("p", CFG, json_mode=True)
    _llm.generate("p", CFG, json_mode=False)
    assert len(list(tmp_path.glob("*.jsonl"))) == 2

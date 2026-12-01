"""DownloadLLMModel against a local HTTP stub, LaunchLLMServer against fake SLURM binaries."""

import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from RareCollab import Setup

BLOB = bytes(range(256)) * 10_000  # 2.56 MB, so several 1 MiB chunks
FILENAME = "Mainline_Support/Model-Q4.gguf_file"
REPO = "acme/Model-GGUF"


@pytest.fixture
def hub():
    """Serves BLOB at the Hugging Face resolve URL, with HEAD, GET and Range."""
    state = {"gets": [], "honor_range": True, "truncate": False}

    class Handler(BaseHTTPRequestHandler):
        def _target(self):
            if self.path != f"/{REPO}/resolve/main/{FILENAME}":
                self.send_error(404)
                return False
            return True

        def do_HEAD(self):
            if self._target():
                self.send_response(200)
                self.send_header("Content-Length", str(len(BLOB)))
                self.end_headers()

        def do_GET(self):
            if not self._target():
                return
            range_header = self.headers.get("Range")
            state["gets"].append(range_header)
            start, code = 0, 200
            if range_header and state["honor_range"]:
                start = int(re.fullmatch(r"bytes=(\d+)-", range_header).group(1))
                code = 206
            body = BLOB[start:]
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2] if state["truncate"] else body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["endpoint"] = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def _download(hub, model_dir):
    return Setup.DownloadLLMModel(model_dir, repo=REPO, filename=FILENAME, endpoint=hub["endpoint"])


def test_download_fresh(hub, tmp_path):
    path = _download(hub, tmp_path / "llm")
    assert path == tmp_path / "llm" / "Model-Q4.gguf"
    assert path.read_bytes() == BLOB
    assert not list(path.parent.glob("*.partial"))


def test_download_is_idempotent(hub, tmp_path):
    _download(hub, tmp_path)
    hub["gets"].clear()
    assert _download(hub, tmp_path).read_bytes() == BLOB
    assert hub["gets"] == []


def test_download_resumes_partial_with_range(hub, tmp_path):
    (tmp_path / "Model-Q4.gguf.partial").write_bytes(BLOB[:1_000_000])
    path = _download(hub, tmp_path)
    assert hub["gets"] == ["bytes=1000000-"]
    assert path.read_bytes() == BLOB


def test_download_restarts_when_server_ignores_range(hub, tmp_path):
    hub["honor_range"] = False
    (tmp_path / "Model-Q4.gguf.partial").write_bytes(BLOB[:1_000_000])
    assert _download(hub, tmp_path).read_bytes() == BLOB


def test_truncated_download_raises_and_leaves_no_model(hub, tmp_path):
    hub["truncate"] = True
    with pytest.raises((RuntimeError, requests.exceptions.RequestException)):
        _download(hub, tmp_path)
    assert not (tmp_path / "Model-Q4.gguf").exists()


# ---------------------------------------------------------------------------
# LaunchLLMServer with fake SLURM / apptainer binaries
# ---------------------------------------------------------------------------


def _fake_bin(directory, name, body):
    path = directory / name
    path.write_text(f"#!/bin/bash\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    """Fake cluster: sbatch keeps the script it was given; the job is RUNNING once, then gone."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    captured = tmp_path / "submitted.sh"
    _fake_bin(bin_dir, "sbatch", f'cp "$2" {captured}; echo 4242')
    # First squeue (the start wait) sees RUNNING; later ones (-o %T) see nothing.
    _fake_bin(
        bin_dir,
        "squeue",
        'case "$*" in *%N*) echo "RUNNING|node7|None";; esac',
    )
    _fake_bin(bin_dir, "sacct", 'echo "OUT_OF_MEMORY|0:125"')
    _fake_bin(bin_dir, "scancel", "true")
    _fake_bin(bin_dir, "apptainer", "true")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(Setup.time, "sleep", lambda _s: None)
    monkeypatch.setattr(Setup, "_LOGIN_ENV_CACHE", {})
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir()
    model.write_bytes(b"gguf")
    return {"captured": captured, "model": model, "log_dir": tmp_path / "logs", "tmp": tmp_path}


def test_job_dying_after_running_fails_fast(slurm):
    slurm["log_dir"].mkdir()
    (slurm["log_dir"] / "llm_server.log").write_text("boot\nCUDA error: out of memory\n")
    began = time.monotonic()
    with pytest.raises(RuntimeError) as err:
        Setup.LaunchLLMServer(
            slurm["model"],
            log_dir=slurm["log_dir"],
            timeout_seconds=1800,
            container="/imgs/llama.sif",
        )
    assert time.monotonic() - began < 15
    assert "OUT_OF_MEMORY" in str(err.value)
    assert "CUDA error: out of memory" in str(err.value)


def test_submitted_script_binds_model_dir_and_runs_sif(slurm):
    with pytest.raises(RuntimeError):
        Setup.LaunchLLMServer(
            slurm["model"],
            log_dir=slurm["log_dir"],
            timeout_seconds=1800,
            container="/imgs/llama.sif",
        )
    exec_line = next(
        line for line in slurm["captured"].read_text().splitlines() if " exec " in line
    )
    model = slurm["model"].resolve()
    assert f"--bind {model.parent} /imgs/llama.sif " in exec_line
    assert f"-m {model} " in exec_line
    assert "-hf" not in exec_line


def test_missing_model_raises_before_submitting(slurm):
    with pytest.raises(FileNotFoundError):
        Setup.LaunchLLMServer(slurm["tmp"] / "nope.gguf", log_dir=slurm["log_dir"])
    assert not slurm["captured"].exists()

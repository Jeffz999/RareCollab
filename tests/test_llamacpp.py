import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from RareCollab import Setup
from RareCollab._lib import _llm


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.delenv("RARECOLLAB_LLM_RECORD", raising=False)
    monkeypatch.delenv("RARECOLLAB_LLM_REPLAY", raising=False)
    state = {"content": ' {"a":1} ', "loading": 0}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                if state["loading"]:
                    state["loading"] -= 1
                    self.send_error(503)
                else:
                    self._send({"status": "ok"})
            elif self.path == "/v1/models":
                self._send({"data": [{"id": "m"}]})
            else:
                self.send_error(404)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/v1/chat/completions":
                self._send({"choices": [{"message": {"content": state["content"]}}]})
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    state["stop"] = lambda: (server.shutdown(), server.server_close())
    yield state
    if server.socket.fileno() != -1:
        state["stop"]()


def test_check_server_ok(stub):
    assert Setup.CheckLLMServer(stub["url"], "m") == ["m"]


def test_check_server_wrong_model(stub):
    with pytest.raises(RuntimeError, match=r"serves \['m'\]"):
        Setup.CheckLLMServer(stub["url"], "x")


def test_check_server_down(stub):
    stub["stop"]()
    with pytest.raises(RuntimeError, match="No llama.cpp server"):
        Setup.CheckLLMServer(stub["url"], "m")


def _cfg(url):
    return {"base_url": url, "model_name": "m", "temperature": 0.7}


def test_generate_strips(stub):
    assert _llm.generate("p", _cfg(stub["url"])) == '{"a":1}'


def test_generate_strips_think(stub):
    stub["content"] = '<think>x</think>{"a":1}'
    assert _llm.generate("p", _cfg(stub["url"])) == '{"a":1}'


def test_local_launch_reuses_loading_server(stub, monkeypatch):
    # A server still loading answers /health with 503; it must be adopted, not duplicated.
    stub["loading"] = 2
    monkeypatch.setattr(Setup.time, "sleep", lambda _s: None)

    def no_popen(*_a, **_k):
        raise AssertionError("started a second server")

    monkeypatch.setattr(Setup.subprocess, "Popen", no_popen)
    port = int(stub["url"].rsplit(":", 1)[1])
    info = Setup.LaunchLocalLLMServer(
        "/no/such/model.gguf", model_name="m", port=port, timeout_seconds=30
    )
    assert info["reused"] is True
    assert stub["loading"] == 0

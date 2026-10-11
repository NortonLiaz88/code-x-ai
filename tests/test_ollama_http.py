"""Talks to a stand-in Ollama server over HTTP, so the real client code path runs without a model."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")

import pytest  # noqa: E402

from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.models.session import Message  # noqa: E402


class FakeOllama(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append((self.path, body))
        reply = {
            "model": body["model"],
            "created_at": "2026-10-11T00:00:00Z",
            "message": {"role": "assistant", "content": '{"answer": "Uma pilha é LIFO.", "tooltip": ["push", "pop"]}'},
            "done": True,
            "done_reason": "stop",
        }
        payload = (json.dumps(reply) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama_url(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeOllama.requests = []
    for name in ("LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield
    server.shutdown()


def test_tutor_reply_comes_from_ollama_by_default(ollama_url):
    reply = TutorModel().chat_with_model(Message(role="user", content="O que é uma pilha?"), [])

    assert reply.answer == "Uma pilha é LIFO."
    assert reply.tooltip == ["push", "pop"]
    path, body = FakeOllama.requests[0]
    assert path == "/api/chat"
    assert body["model"] == "qwen2.5:7b"
    assert body["format"] == "json"

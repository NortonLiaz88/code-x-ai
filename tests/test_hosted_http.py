"""Talks to stand-ins for the hosted APIs over HTTP on this machine, so the real
client code of each provider runs without a key, a cost or the internet."""

import asyncio
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")

import pytest  # noqa: E402

from benchmark import run  # noqa: E402
from src.infra.llm import provider  # noqa: E402
from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.models.bot_reply import NO_ANSWER, BotReply  # noqa: E402
from src.models.session import Message  # noqa: E402

HOSTED = ("groq", "anthropic", "gemini")
ALL = (*HOSTED, "ollama")
QUESTION = Message(role="user", content="O que é uma pilha?")
REPLY = '{"answer": "Uma pilha é LIFO.", "tooltip": ["push", "pop"], "topic": "Pilhas"}'
STREAM = ["Uma pilha ", "é LIFO.\n###", "META###\n", '{"tooltip": ["push"], "topic": "Pilhas"}']


def ollama_reply(text):
    return {
        "model": "qwen2.5:7b", "created_at": "2026-12-31T00:00:00Z", "done": True,
        "done_reason": "length" if FakeApis.cut else "stop", "message": {"role": "assistant", "content": text},
    }


def ollama_events(parts):
    lines = [{**ollama_reply(part), "done": False, "done_reason": None} for part in parts] + [ollama_reply("")]
    return "".join(json.dumps(line) + "\n" for line in lines)


def groq_reply(text):
    return {
        "id": "1", "object": "chat.completion", "created": 1, "model": "llama-3.3-70b-versatile",
        "choices": [{
            "index": 0, "finish_reason": "length" if FakeApis.cut else "stop",
            "message": {"role": "assistant", "content": text},
        }],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200},
    }


def claude_stop():
    return "max_tokens" if FakeApis.cut else "end_turn"


def claude_reply(text):
    return {
        "id": "1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        # A refused question comes back with no text at all.
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": claude_stop() if text else "refusal", "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    }


def gemini_reply(text, last=True):
    reply = {
        "modelVersion": "gemini-3.8-flash",
        "candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": text}]}}],
    }
    if last:
        reply["candidates"][0]["finishReason"] = "MAX_TOKENS" if FakeApis.cut else "STOP"
        # The thinking is counted apart from the answer, and paid like it.
        reply["usageMetadata"] = {
            "promptTokenCount": 1000, "candidatesTokenCount": 150, "thoughtsTokenCount": 50, "totalTokenCount": 1200,
        }
    return reply


def groq_events(parts):
    def chunk(delta, finish=None):
        return {
            "id": "1", "object": "chat.completion.chunk", "created": 1, "model": "llama-3.3-70b-versatile",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    events = [chunk({"role": "assistant", "content": part}) for part in parts] + [chunk({}, "length" if FakeApis.cut else "stop")]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def claude_events(parts):
    start = {**claude_reply("-"), "content": [], "stop_reason": None}
    events = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}} for part in parts),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta", "delta": {"stop_reason": claude_stop(), "stop_sequence": None},
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def gemini_events(parts):
    events = [gemini_reply(part, last=index == len(parts) - 1) for index, part in enumerate(parts)]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


class FakeApis(BaseHTTPRequestHandler):
    requests = []
    text = REPLY
    stream = STREAM
    cut = False
    delay = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeApis.requests.append((self.path, body, {name.lower(): value for name, value in self.headers.items()}))
        time.sleep(FakeApis.delay)
        if "/chat/completions" in self.path:
            reply, events, streaming = groq_reply, groq_events, body.get("stream")
        elif "/messages" in self.path:
            reply, events, streaming = claude_reply, claude_events, body.get("stream")
        elif self.path == "/api/chat":
            # Ollama's client reads lines of JSON, streaming or not.
            whole = body.get("format") == "json"
            lines = json.dumps(ollama_reply(FakeApis.text)) + "\n" if whole else ollama_events(FakeApis.stream)
            return self.send(lines, "application/x-ndjson")
        else:
            reply, events, streaming = gemini_reply, gemini_events, "streamGenerateContent" in self.path
        if streaming:
            self.send(events(FakeApis.stream), "text/event-stream")
        else:
            self.send(json.dumps(reply(FakeApis.text)), "application/json")

    def send(self, text, content_type):
        payload = text.encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The client gave up waiting, as the timeout test wants.

    def log_message(self, *args):
        pass


@pytest.fixture
def apis(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApis)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeApis.requests, FakeApis.text, FakeApis.stream, FakeApis.cut, FakeApis.delay = [], REPLY, STREAM, False, 0
    url = f"http://127.0.0.1:{server.server_port}"
    for name in ("LLM_PROVIDER", "LLM_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name in ("GROQ_API_BASE", "ANTHROPIC_API_URL", "GOOGLE_GEMINI_BASE_URL", "OLLAMA_URL"):
        monkeypatch.setenv(name, url)
    for variable, _ in provider.API_KEYS.values():
        monkeypatch.setenv(variable, f"test-{variable}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield FakeApis
    server.shutdown()


@pytest.mark.parametrize("name", HOSTED)
def test_a_hosted_provider_answers_in_the_reply_format(apis, monkeypatch, name):
    monkeypatch.setenv("LLM_PROVIDER", name)

    answer = TutorModel().ask(QUESTION, [])

    assert answer.parsed
    assert answer.reply.answer == "Uma pilha é LIFO."
    assert answer.reply.tooltip == ["push", "pop"] and answer.reply.topic == "Pilhas"
    # What the provider says it charged for, Gemini's thinking included.
    assert (answer.input_tokens, answer.output_tokens) == (1000, 200)
    path, body, headers = apis.requests[0]
    assert provider.DEFAULT_MODELS[name] in path + json.dumps(body)
    # Its own key, and only that one.
    sent = json.dumps(headers)
    keys = {other: f"test-{variable}" in sent for other, (variable, _) in provider.API_KEYS.items()}
    assert keys == {other: other == name for other in HOSTED}


@pytest.mark.parametrize("name", HOSTED)
def test_a_hosted_provider_streams_plain_text_and_then_the_reply(apis, monkeypatch, name):
    monkeypatch.setenv("LLM_PROVIDER", name)

    events = stream_events()

    deltas = [value for kind, value in events if kind == "delta"]
    kind, reply = events[-1]
    assert len(deltas) > 1 and "META" not in "".join(deltas)
    assert kind == "done" and reply.answer == "Uma pilha é LIFO."
    assert reply.tooltip == ["push"] and reply.topic == "Pilhas"


def test_claude_gets_the_reply_schema_only_when_it_must_write_json(apis, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")

    provider.build_chat_model().invoke("?")
    provider.build_chat_model(json_mode=False).invoke("?")

    (_, asked_json, _), (_, asked_text, _) = apis.requests
    output = asked_json["output_config"]["format"]
    assert output["type"] == "json_schema"
    assert output["schema"]["required"] == ["answer", "tooltip", "topic"]
    assert output["schema"]["additionalProperties"] is False
    assert "output_config" not in asked_text
    for body in (asked_json, asked_text):
        assert body["thinking"] == {"type": "disabled"}
        assert not {"temperature", "top_p", "top_k"} & set(body)


def test_gemini_gets_json_mode_only_when_it_must_write_json(apis, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    provider.build_chat_model().invoke("?")
    provider.build_chat_model(json_mode=False).invoke("?")

    asked_json, asked_text = (body["generationConfig"] for _, body, _ in apis.requests)
    assert asked_json["responseMimeType"] == "application/json"
    assert "responseMimeType" not in asked_text
    for config in (asked_json, asked_text):
        assert config["thinkingConfig"] == {"thinking_level": "LOW"}
        assert "temperature" not in config


def test_every_hosted_request_carries_the_output_limit(apis):
    for name in HOSTED:
        for json_mode in (True, False):
            provider.build_chat_model_for(name, provider.DEFAULT_MODELS[name], json_mode).invoke("?")

    limits = [
        body.get("max_tokens") or body.get("generationConfig", {}).get("maxOutputTokens")
        for _, body, _ in apis.requests
    ]
    assert limits == [provider.MAX_OUTPUT_TOKENS] * 6


def stream_events():
    async def collect():
        return [event async for event in TutorModel().stream_with_model(QUESTION, [])]

    return asyncio.run(collect())


@pytest.mark.parametrize("name", ALL)
def test_an_answer_the_provider_cut_is_not_shown_as_whole(apis, monkeypatch, name):
    monkeypatch.setenv("LLM_PROVIDER", name)
    apis.text = "O `for` repete 3 vezes. Veja"
    assert TutorModel().ask(QUESTION, []).reply.answer == apis.text

    apis.cut = True
    answer = TutorModel().ask(QUESTION, [])

    assert answer.reply.answer == NO_ANSWER
    assert not answer.parsed


@pytest.mark.parametrize("name", ALL)
def test_a_streamed_answer_the_provider_cut_ends_with_try_again(apis, monkeypatch, name):
    monkeypatch.setenv("LLM_PROVIDER", name)
    apis.cut, apis.stream = True, ["O `for` repete ", "3 vezes. Veja"]

    assert stream_events()[-1] == ("done", BotReply(answer=NO_ANSWER))


@pytest.mark.parametrize("name", ALL)
def test_a_stream_cut_after_the_answer_keeps_it(apis, monkeypatch, name):
    monkeypatch.setenv("LLM_PROVIDER", name)
    apis.cut, apis.stream = True, ["Uma pilha é LIFO.\n###META###\n", '{"tooltip": ["pu']

    assert stream_events()[-1] == ("done", BotReply(answer="Uma pilha é LIFO."))


@pytest.mark.parametrize("name", ALL)
def test_a_provider_that_never_answers_is_given_up_on(apis, monkeypatch, name):
    monkeypatch.setattr(provider, "TIMEOUT_SECONDS", 0.2)
    apis.delay = 5
    chat = provider.build_chat_model_for(name, provider.DEFAULT_MODELS[name])

    started = time.perf_counter()
    with pytest.raises(Exception, match="(?i)time"):
        chat.invoke("?")

    assert time.perf_counter() - started < apis.delay
    # Ollama's client doesn't try again; it waits for both tries at once.
    assert len(apis.requests) == (1 if name == "ollama" else provider.MAX_TRIES)


def test_two_tries_fit_in_the_time_the_api_waits():
    api_timeout = 120  # TUTOR_TIMEOUT_MS in code-x-node-api
    assert provider.TIMEOUT_SECONDS * provider.MAX_TRIES < api_timeout


def test_a_refused_question_gets_the_standard_message(apis, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    apis.text = ""

    answer = TutorModel().ask(QUESTION, [])

    assert not answer.parsed
    assert answer.reply.answer == NO_ANSWER


def test_the_benchmark_runs_the_models_with_a_key_and_skips_the_rest(apis, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    prices = {"usd_per_million_input": 1.0, "usd_per_million_output": 5.0}
    models = [
        {"name": "Claude", "provider": "anthropic", "model": "claude-haiku-5-5", **prices},
        {"name": "Llama", "provider": "groq", "model": "llama-3.3-70b-versatile", **prices},
        {"name": "Gemini", "provider": "gemini", "model": "gemini-3.8-flash", **prices},
    ]
    file = tmp_path / "models.json"
    file.write_text(json.dumps({"questions_per_conversation": 5, "models": models}), encoding="utf-8")

    assert run.main(["--models", str(file), "--limit", "2"]) == 0

    claude, llama, gemini = capsys.readouterr().out.splitlines()[2:5]
    assert claude.startswith("| Claude | skipped: LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY (a Claude API key). |")
    # 5 questions of 1000 tokens in and 200 out.
    for name, row in (("Llama", llama), ("Gemini", gemini)):
        assert row.startswith(f"| {name} | 2 |")
        assert row.endswith("| US$ 0.0100 |")

import json
import os

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import main  # noqa: E402
from src.infra.llm.stream_split import MetaSplitter, parse_meta  # noqa: E402
from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.infra.repository.session_repository import SessionRepository  # noqa: E402
from src.models.session import Message  # noqa: E402
from src.models.text import whole_characters  # noqa: E402
from src.ui.routes import chat  # noqa: E402

RAW = 'Uma **pilha** guarda itens.\nO último entra e sai primeiro.\n###META###\n{"tooltip": ["push", "pop"], "topic": "Pilhas"}'


def split_in(raw, size):
    splitter = MetaSplitter()
    shown = "".join(splitter.feed(raw[i : i + size]) for i in range(0, len(raw), size))
    return shown + splitter.finish(), splitter


def test_the_marker_never_reaches_the_student_whatever_the_chunk_size():
    for size in range(1, 15):
        shown, splitter = split_in(RAW, size)

        assert "#" not in shown
        assert shown.strip() == "Uma **pilha** guarda itens.\nO último entra e sai primeiro."
        assert splitter.reply().tooltip == ["push", "pop"]
        assert splitter.reply().topic == "Pilhas"


def test_a_reply_without_marker_is_all_answer():
    shown, splitter = split_in("Só a resposta.", 3)

    assert shown == "Só a resposta."
    assert splitter.reply().tooltip == []
    assert splitter.reply().topic == ""


def test_unreadable_metadata_gives_no_quick_replies():
    assert parse_meta("not json") == ([], "")
    assert parse_meta('```json\n{"tooltip": ["a"], "topic": "T"}\n```') == (["a"], "T")


def test_metadata_nested_too_deep_gives_no_quick_replies():
    deep = "[" * 100_000 + "]" * 100_000
    assert parse_meta('{"tooltip": ' + deep + "}") == ([], "")


@pytest.mark.parametrize(
    "text, whole",
    [
        ("a \ud83d\ude00 b", "a 😀 b"),
        ("a \ud83d b", "a  b"),
        ("\ude00fim", "fim"),
        ("fim\ud83d", "fim"),
        ("Você já viu 😀?", "Você já viu 😀?"),
    ],
)
def test_half_an_emoji_is_joined_or_dropped(text, whole):
    assert whole_characters(text) == whole


def test_half_an_emoji_loses_neither_the_answer_nor_the_question(monkeypatch):
    pushed = []
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: None))
    monkeypatch.setattr(SessionRepository, "create_session", classmethod(lambda cls, session: None))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, s, m: pushed.append(m)))
    monkeypatch.setattr(SessionRepository, "update_session", classmethod(lambda cls, s, u: None))
    raw = 'Muito bem \ud83d!\n###META###\n{"tooltip": ["push \\ud83d", "\\ud83d"], "topic": "Pilhas \\ude00"}'

    async def model(message, history, **context):
        splitter = MetaSplitter()
        yield "delta", splitter.feed(raw)
        yield "done", splitter.reply()

    monkeypatch.setattr(chat.model_wrapper, "stream_with_model", model)

    response = TestClient(main.app).post(
        "/response/stream",
        content='{"session_id": "s1", "message": "O que \\ud83d \u00e9?"}'.encode(),
        headers={"Content-Type": "application/json"},
    )

    kind, reply = parse_sse(response.text)[-1]
    assert kind == "done"
    assert (reply["answer"], reply["tooltip"], reply["topic"]) == ("Muito bem !", ["push"], "Pilhas")
    assert [m.content for m in pushed] == ["O que  é?", "Muito bem !"]
    for message in pushed:
        message.content.encode("utf-8")


def test_the_model_stream_becomes_deltas_then_a_reply():
    model = TutorModel(stream_chat=GenericFakeChatModel(messages=iter([AIMessage(content=RAW)])))

    async def collect():
        return [event async for event in model.stream_with_model(Message(role="user", content="?"), [])]

    import asyncio

    events = asyncio.run(collect())
    deltas = [value for kind, value in events if kind == "delta"]
    kind, reply = events[-1]

    assert len(deltas) > 1
    assert "".join(deltas).strip() == reply.answer
    assert kind == "done" and reply.tooltip == ["push", "pop"] and reply.topic == "Pilhas"


def parse_sse(body):
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_the_stream_route_sends_deltas_and_saves_the_turn(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    pushed, updates = [], []
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: None))
    monkeypatch.setattr(SessionRepository, "create_session", classmethod(lambda cls, session: None))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, s, m: pushed.append(m)))
    monkeypatch.setattr(SessionRepository, "update_session", classmethod(lambda cls, s, u: updates.append(u)))
    monkeypatch.setattr(
        chat.model_wrapper, "_stream_chat", GenericFakeChatModel(messages=iter([AIMessage(content=RAW)]))
    )

    response = TestClient(main.app).post("/response/stream", json={"session_id": "s1", "message": "O que é?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert {kind for kind, _ in events[:-1]} == {"delta"}
    assert events[-1] == (
        "done",
        {
            "answer": "Uma **pilha** guarda itens.\nO último entra e sai primeiro.",
            "tooltip": ["push", "pop"],
            "topic": "Pilhas",
            "scenario": "concept",
            "subject": None,
            "suggested_subject": None,
            "provider": "ollama",
            "model": "qwen2.5:7b",
        },
    )
    assert [(m.role, m.content) for m in pushed] == [
        ("user", "O que é?"),
        ("assistant", "Uma **pilha** guarda itens.\nO último entra e sai primeiro."),
    ]
    assert updates == [{"scenario": "concept", "scenario_start": 0}, {"topic": "Pilhas"}]


def test_a_failing_model_ends_the_stream_with_an_error(monkeypatch):
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: None))
    monkeypatch.setattr(SessionRepository, "create_session", classmethod(lambda cls, session: None))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, s, m: None))

    async def broken(message, history, **context):
        raise RuntimeError("model down")
        yield  # pragma: no cover

    monkeypatch.setattr(chat.model_wrapper, "stream_with_model", broken)

    response = TestClient(main.app).post("/response/stream", json={"session_id": "s1", "message": "?"})

    assert parse_sse(response.text)[-1][0] == "error"

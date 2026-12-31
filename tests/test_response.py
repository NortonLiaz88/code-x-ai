import os

# The app reads these at import time; the Mongo client connects lazily.
os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")
os.environ.setdefault("API_KEY", "test")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from src.infra.repository.session_repository import SessionRepository  # noqa: E402
from src.models.bot_reply import BotReply  # noqa: E402
from src.models.session import Message, Session  # noqa: E402
from src.ui.routes import chat  # noqa: E402


def test_response_returns_answer_and_quick_replies(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    stored = {}
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: None))
    monkeypatch.setattr(
        SessionRepository, "create_session", classmethod(lambda cls, session: stored.setdefault("session", session))
    )
    monkeypatch.setattr(
        SessionRepository,
        "update_session",
        classmethod(lambda cls, session_id, updates: stored.setdefault("updates", []).append(updates)),
    )
    monkeypatch.setattr(
        SessionRepository,
        "push_message",
        classmethod(lambda cls, session_id, message: stored.setdefault("pushed", []).append(message)),
    )
    def fake_model(message, history, **context):
        stored["history"] = history
        return BotReply(answer="Um laço repete código.", tooltip=["for", "while"], topic="Laços")

    monkeypatch.setattr(chat.model_wrapper, "chat_with_model", fake_model)

    response = TestClient(main.app).post("/response", json={"session_id": "s1", "message": "O que é um laço?"})

    assert response.status_code == 200
    assert response.json() == {
        "messages": [
            {
                "answer": "Um laço repete código.",
                "tooltip": ["for", "while"],
                "topic": "Laços",
                "scenario": "concept",
                "subject": None,
                "suggested_subject": None,
                "provider": "ollama",
                "model": "qwen2.5:7b",
            }
        ]
    }
    assert stored["session"]["id"] == "s1"
    assert [(m.role, m.content) for m in stored["pushed"]] == [
        ("user", "O que é um laço?"),
        ("assistant", "Um laço repete código."),
    ]
    assert stored["history"] == []
    assert stored["updates"] == [{"scenario": "concept", "scenario_start": 0}, {"topic": "Laços"}]


def test_response_rejects_a_request_without_message():
    response = TestClient(main.app).post("/response", json={"session_id": "s1"})

    assert response.status_code == 422


@pytest.mark.parametrize("path", ["/response", "/response/stream"])
def test_a_message_fits_up_to_its_limit(monkeypatch, path):
    asked = []

    async def fake_service(self, session_id, message, scenario=None, subject=None):
        asked.append(len(message.content))
        return {}

    async def fake_stream(self, session_id, message, scenario=None, subject=None):
        asked.append(len(message.content))
        yield "done", {}

    monkeypatch.setattr(chat.ChatService, "handle_message", fake_service)
    monkeypatch.setattr(chat.ChatService, "handle_message_stream", fake_stream)
    client = TestClient(main.app)

    fits = client.post(path, json={"session_id": "s1", "message": "x" * 4000})
    too_long = client.post(path, json={"session_id": "s1", "message": "x" * 4001})

    assert fits.status_code == 200
    assert too_long.status_code == 422
    assert too_long.json()["detail"][0]["loc"] == ["body", "message"]
    assert asked == [4000]


def test_an_existing_topic_is_kept(monkeypatch):
    updates = []
    existing = Session(id="s1", messages=[Message(role="user", content="Oi")], topic="Laços")
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: existing))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, session_id, message: None))
    monkeypatch.setattr(
        SessionRepository, "update_session", classmethod(lambda cls, session_id, data: updates.append(data))
    )
    monkeypatch.setattr(
        chat.model_wrapper,
        "chat_with_model",
        lambda message, history, **context: BotReply(answer="ok", tooltip=[], topic="Recursão"),
    )

    response = TestClient(main.app).post("/response", json={"session_id": "s1", "message": "E recursão?"})

    assert response.status_code == 200
    assert all("topic" not in update for update in updates)

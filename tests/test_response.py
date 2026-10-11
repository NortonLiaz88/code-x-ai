import os

# The app reads these at import time; the Mongo client connects lazily.
os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")
os.environ.setdefault("API_KEY", "test")

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from src.infra.repository.session_repository import SessionRepository  # noqa: E402
from src.models.bot_reply import BotReply  # noqa: E402
from src.ui.routes import chat  # noqa: E402


def test_response_returns_answer_and_quick_replies(monkeypatch):
    stored = {}
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: None))
    monkeypatch.setattr(
        SessionRepository, "create_session", classmethod(lambda cls, session: stored.setdefault("session", session))
    )
    monkeypatch.setattr(
        SessionRepository, "push_message", classmethod(lambda cls, session_id, message: stored.setdefault("reply", message))
    )
    monkeypatch.setattr(
        chat.model_wrapper,
        "chat_with_model",
        lambda message, messages: BotReply(answer="Um laço repete código.", tooltip=["for", "while"]),
    )

    response = TestClient(main.app).post("/response", json={"session_id": "s1", "message": "O que é um laço?"})

    assert response.status_code == 200
    assert response.json() == {"messages": [{"answer": "Um laço repete código.", "tooltip": ["for", "while"]}]}
    assert stored["session"]["id"] == "s1"
    assert stored["reply"].role == "assistant"


def test_response_rejects_a_request_without_message():
    response = TestClient(main.app).post("/response", json={"session_id": "s1"})

    assert response.status_code == 422

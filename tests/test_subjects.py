import os

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")
os.environ.setdefault("API_KEY", "test")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

import main  # noqa: E402
from src.infra.llm.subjects import SUBJECTS, classify_subject, redirect_to, subject_rules  # noqa: E402
from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.infra.repository.session_repository import SessionRepository  # noqa: E402
from src.models.bot_reply import BotReply  # noqa: E402
from src.models.session import Message, Session  # noqa: E402
from src.services.chat.chat_service import ChatService  # noqa: E402
from src.ui.routes import chat  # noqa: E402


@pytest.mark.parametrize(
    "text, subject",
    [
        ("Como funciona uma pilha?", "data_structures"),
        ("O que é uma árvore binária de busca?", "data_structures"),
        ("Qual a complexidade do bubble sort?", "algorithms"),
        ("Como faço uma busca binária?", "algorithms"),
        ("O que é recursão?", "recursion_dp"),
        ("Explica programação dinâmica com memoização", "recursion_dp"),
        ("O que é uma variável?", None),
        ("o que é uma lista?", None),
        # Two subjects at once: no guess.
        ("Ordenar uma pilha com recursão", None),
    ],
)
def test_a_message_names_its_subject(text, subject):
    assert classify_subject(text) == subject


def test_a_question_for_another_agent_is_redirected_but_not_one_for_this_agent():
    assert redirect_to("fundamentals", "Como funciona uma fila?") == "data_structures"
    assert redirect_to("data_structures", "Como funciona uma fila?") is None
    assert redirect_to("data_structures", "Busca em árvore tem que complexidade?") is None
    assert redirect_to("algorithms", "O que é um laço for?") is None
    assert redirect_to(None, "O que é recursão?") is None


def test_each_agent_names_its_scope_mistakes_and_the_others():
    for subject in SUBJECTS:
        assert subject_rules(subject).startswith("Agente:")
    rules = subject_rules("recursion_dp")
    assert "caso base" in rules
    assert "Fundamentos, Estruturas de dados, Algoritmos" in rules
    assert subject_rules(None) == ""


def test_the_agent_reaches_the_prompt():
    seen = {}

    class Recorder(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            seen["prompt"] = messages[0].content
            return super()._call(messages, stop, run_manager, **kwargs)

    model = TutorModel(chat=Recorder(responses=['{"answer": "ok", "tooltip": []}'] * 2))
    model.chat_with_model(Message(role="user", content="?"), [], subject="algorithms")
    assert "Agente: Algoritmos." in seen["prompt"]
    model.chat_with_model(Message(role="user", content="?"), [])
    assert "Agente:" not in seen["prompt"]


def test_the_subject_is_picked_read_or_kept():
    question = Message(role="user", content="O que é recursão?")
    existing = Session(id="s1", subject="data_structures")
    assert ChatService.pick_subject(None, question, None) == ("recursion_dp", None)
    assert ChatService.pick_subject(None, question, "recursion_dp") == ("recursion_dp", None)
    assert ChatService.pick_subject(existing, question, None) == ("data_structures", "recursion_dp")
    assert ChatService.pick_subject(None, Message(role="user", content="Oi"), None) == (None, None)


def mock_session(monkeypatch, existing):
    pushed, updates = [], []
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: existing))
    monkeypatch.setattr(SessionRepository, "create_session", classmethod(lambda cls, session: None))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, s, m: pushed.append(m)))
    monkeypatch.setattr(SessionRepository, "update_session", classmethod(lambda cls, s, u: updates.append(u)))
    return pushed, updates


def test_a_question_for_another_agent_gets_a_pointer_without_a_model_call(monkeypatch):
    pushed, _ = mock_session(monkeypatch, Session(id="s1", subject="fundamentals", scenario="concept"))

    def no_model(*args, **kwargs):
        raise AssertionError("the model should not be asked")

    monkeypatch.setattr(chat.model_wrapper, "chat_with_model", no_model)

    response = TestClient(main.app).post("/response", json={"session_id": "s1", "message": "Como funciona uma fila?"})

    reply = response.json()["messages"][0]
    assert reply["suggested_subject"] == "data_structures"
    assert reply["subject"] == "fundamentals"
    assert "Estruturas de dados" in reply["answer"]
    assert [m.role for m in pushed] == ["user", "assistant"]


def test_the_picked_subject_is_saved_and_passed_to_the_tutor(monkeypatch):
    _, updates = mock_session(monkeypatch, None)
    seen = {}

    def fake_model(message, history, **context):
        seen.update(context)
        return BotReply(answer="Uma pilha guarda itens.", tooltip=[], topic="Pilhas")

    monkeypatch.setattr(chat.model_wrapper, "chat_with_model", fake_model)

    response = TestClient(main.app).post(
        "/response", json={"session_id": "s1", "message": "O que é?", "subject": "data_structures"}
    )

    assert response.json()["messages"][0]["subject"] == "data_structures"
    assert seen["subject"] == "data_structures"
    assert updates[0]["subject"] == "data_structures"


def test_an_unknown_subject_is_rejected():
    response = TestClient(main.app).post("/response", json={"session_id": "s1", "message": "?", "subject": "física"})

    assert response.status_code == 422


def test_the_stream_points_to_another_agent_too(monkeypatch):
    mock_session(monkeypatch, Session(id="s1", subject="data_structures"))

    async def no_model(*args, **kwargs):
        raise AssertionError("the model should not be asked")
        yield  # pragma: no cover

    monkeypatch.setattr(chat.model_wrapper, "stream_with_model", no_model)

    response = TestClient(main.app).post("/response/stream", json={"session_id": "s1", "message": "O que é recursão?"})

    assert "event: delta" in response.text
    assert '"suggested_subject": "recursion_dp"' in response.text

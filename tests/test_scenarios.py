import asyncio
import os
import re

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")
os.environ.setdefault("API_KEY", "test")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

import main  # noqa: E402
from src.infra.llm import tutor_model  # noqa: E402
from src.infra.llm.scenarios import MAX_HINT_LEVEL, SCENARIOS, classify, hint_level, scenario_rules  # noqa: E402
from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.infra.repository.session_repository import SessionRepository  # noqa: E402
from src.models.bot_reply import REPEAT_ANSWER, BotReply  # noqa: E402
from src.models.session import Message, Session  # noqa: E402
from src.services.chat.chat_service import ChatService  # noqa: E402
from src.ui.routes import chat  # noqa: E402


@pytest.mark.parametrize(
    "text, scenario",
    [
        ("O que é um laço for?", "concept"),
        ("Como funciona a recursão?", "concept"),
        ("Qual a diferença entre lista e tupla?", "concept"),
        ("deu NameError: name 'x' is not defined", "fix_error"),
        ("meu código não funciona\nfor i in range(3)\n    print(i)", "fix_error"),
        ("Traceback (most recent call last):", "fix_error"),
        ("o que esse código faz?\n```python\nx = [1, 2]\nprint(x[0])\n```", "read_code"),
        ("o que faz isso: for i in range(3): print(i * 2)", "read_code"),
        ("Me dê um exercício de listas", "practice"),
        ("Quero praticar funções", "practice"),
        ("Como faço um programa que soma dois números?", "plan"),
        ("Escreva um programa que conta vogais", "plan"),
        ("Oi", "general"),
        ("for", "general"),
    ],
)
def test_a_free_text_message_gets_its_scenario(text, scenario):
    assert classify(text) == scenario


def test_the_hint_level_climbs_one_step_per_try_and_stops_at_the_top():
    tries = [Message(role="user", content="?"), Message(role="assistant", content="!")]
    assert hint_level([]) == 1
    assert hint_level(tries) == 2
    assert hint_level(tries * 10) == MAX_HINT_LEVEL


def test_each_scenario_has_rules_and_the_ladder_marks_the_current_level():
    for scenario in SCENARIOS:
        assert scenario_rules(scenario).startswith("Modo:")
    rules = scenario_rules("fix_error", 2)
    assert "Nível de ajuda atual: 2 de 4" in rules
    assert "sem mostrar o código corrigido.  <- nível atual" in rules
    assert "{ladder}" not in scenario_rules("plan", 1)
    assert "Nível de ajuda" not in scenario_rules("concept", 3)


def recorder():
    seen = {}

    class Recorder(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            seen["prompt"] = messages[0].content
            return super()._call(messages, stop, run_manager, **kwargs)

    return TutorModel(chat=Recorder(responses=['{"answer": "ok", "tooltip": []}'] * 5)), seen


def test_the_scenario_rules_reach_the_prompt():
    model, seen = recorder()
    history = [Message(role="user", content="erro"), Message(role="assistant", content="Qual linha?")]

    model.chat_with_model(Message(role="user", content="linha 3"), history, scenario="fix_error")
    assert "Modo: resolver um erro." in seen["prompt"]
    assert "Nível de ajuda atual: 2 de 4" in seen["prompt"]

    model.chat_with_model(Message(role="user", content="linha 3"), history, scenario="fix_error", scenario_history=[])
    assert "Nível de ajuda atual: 1 de 4" in seen["prompt"]

    model.chat_with_model(Message(role="user", content="?"), [])
    assert "Modo: pergunta livre." in seen["prompt"]


def test_the_model_reads_the_last_20_messages_and_the_conversation_stays_whole():
    model, seen = recorder()
    history = numbered(50)

    model.chat_with_model(Message(role="user", content="pergunta nova"), history)

    assert [i for i in range(50) if f"<{i}>" in seen["prompt"]] == list(range(30, 50))
    assert "Você é um tutor de programação" in seen["prompt"] and "pergunta nova" in seen["prompt"]
    assert len(history) == 50


def numbered(count):
    return [Message(role="user" if i % 2 == 0 else "assistant", content=f"<{i}>") for i in range(count)]


@pytest.mark.parametrize("scenario", [name for name in SCENARIOS if name != "general"])
@pytest.mark.parametrize(
    "start, read",
    [
        (10, [10, *range(30, 50)]),  # the scenario began before the last 20 messages
        (28, [28, *range(30, 50)]),
        (30, list(range(30, 50))),  # its first message is among them, and goes once
        (44, list(range(30, 50))),
        (50, list(range(30, 50))),  # it begins with this question
    ],
)
def test_the_message_that_began_the_scenario_is_always_read(scenario, start, read):
    model, seen = recorder()
    history = numbered(50)

    model.chat_with_model(
        Message(role="user", content="?"), history, scenario=scenario, scenario_history=history[start:]
    )

    assert [int(number) for number in re.findall(r"<(\d+)>", seen["prompt"])] == read


@pytest.mark.parametrize(
    "start, limit, level",
    [
        (48, 20, 2),  # one try in this scenario, however long the conversation before it
        (44, 2, 4),  # three tries, more than the model reads
    ],
)
def test_the_hint_level_counts_every_try_of_the_scenario(monkeypatch, start, limit, level):
    monkeypatch.setattr(tutor_model, "MAX_HISTORY_MESSAGES", limit)
    model, seen = recorder()
    history = numbered(50)

    model.chat_with_model(
        Message(role="user", content="?"), history, scenario="fix_error", scenario_history=history[start:]
    )

    assert f"Nível de ajuda atual: {level} de 4" in seen["prompt"]


@pytest.mark.parametrize("streaming", [False, True])
def test_an_answer_from_long_ago_is_still_a_repeat(monkeypatch, streaming):
    long_ago = Session(id="s1", messages=numbered(50), scenario="concept")
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: long_ago))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, s, m: None))
    monkeypatch.setattr(SessionRepository, "update_session", classmethod(lambda cls, s, u: None))
    model = TutorModel(
        chat=FakeListChatModel(responses=['{"answer": "<1>", "topic": "Laços"}']),
        stream_chat=FakeListChatModel(responses=["<1>"]),
    )
    service, question = ChatService(model_wrapper=model), Message(role="user", content="?")

    async def ask():
        if not streaming:
            return await service.handle_message("s1", question)
        return [data async for _, data in service.handle_message_stream("s1", question)][-1]

    assert asyncio.run(ask())["answer"] == REPEAT_ANSWER


def session(scenario=None, start=0, messages=2):
    return Session(
        id="s1",
        messages=[Message(role="user" if i % 2 == 0 else "assistant", content=str(i)) for i in range(messages)],
        scenario=scenario,
        scenario_start=start,
    )


def test_the_students_pick_wins_and_starts_the_ladder_again():
    assert ChatService.pick_scenario(session("concept"), Message(role="user", content="erro"), "plan") == ("plan", 2)
    assert ChatService.pick_scenario(session("plan", 0), Message(role="user", content="?"), "plan") == ("plan", 0)


def test_a_specific_scenario_sticks_and_a_free_one_is_read_again():
    error = Message(role="user", content="deu TypeError")
    assert ChatService.pick_scenario(None, error, None) == ("fix_error", 0)
    assert ChatService.pick_scenario(session("concept"), error, None) == ("concept", 0)
    assert ChatService.pick_scenario(session("general"), error, None) == ("fix_error", 2)
    assert ChatService.pick_scenario(session("general"), Message(role="user", content="ok"), None) == ("general", 0)


def test_the_route_takes_a_picked_scenario_and_returns_it(monkeypatch):
    seen, updates = {}, []
    monkeypatch.setattr(SessionRepository, "get_session", classmethod(lambda cls, session_id: session("concept")))
    monkeypatch.setattr(SessionRepository, "push_message", classmethod(lambda cls, s, m: None))
    monkeypatch.setattr(SessionRepository, "update_session", classmethod(lambda cls, s, u: updates.append(u)))

    def fake_model(message, history, **context):
        seen.update(context)
        return BotReply(answer="Qual é a entrada?", tooltip=[], topic="")

    monkeypatch.setattr(chat.model_wrapper, "chat_with_model", fake_model)

    response = TestClient(main.app).post(
        "/response", json={"session_id": "s1", "message": "soma", "scenario": "plan"}
    )

    assert response.status_code == 200
    assert response.json()["messages"][0]["scenario"] == "plan"
    assert seen["scenario"] == "plan" and seen["scenario_history"] == []
    assert updates == [{"scenario": "plan", "scenario_start": 2}]


def test_an_unknown_scenario_is_rejected():
    response = TestClient(main.app).post("/response", json={"session_id": "s1", "message": "?", "scenario": "x"})

    assert response.status_code == 422

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")

import pytest  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402
from langchain_ollama import ChatOllama  # noqa: E402

from src.infra.llm import provider, tutor_model  # noqa: E402
from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.models.bot_reply import NO_ANSWER  # noqa: E402
from src.models.session import Message  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    keys = [variable for variable, _ in provider.API_KEYS.values()]
    for name in ("LLM_PROVIDER", "LLM_MODEL", "GROQ_MODEL", "OLLAMA_URL", *keys):
        monkeypatch.delenv(name, raising=False)


def test_ollama_is_the_default_provider():
    chat = provider.build_chat_model()

    assert isinstance(chat, ChatOllama)
    assert chat.model == "qwen2.5:7b"
    assert chat.base_url == "http://localhost:11434"
    assert chat.format == "json"
    assert chat.num_predict == provider.MAX_OUTPUT_TOKENS


def test_ollama_model_and_url_come_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "llama3.1:8b")
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")

    chat = provider.build_chat_model()

    assert chat.model == "llama3.1:8b"
    assert chat.base_url == "http://ollama:11434"


def test_groq_is_one_env_change(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("API_KEY", "test-key")

    chat = provider.build_chat_model()

    assert isinstance(chat, ChatGroq)
    assert chat.model_name == "llama-3.3-70b-versatile"


def test_groq_still_reads_the_old_model_variable(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")

    assert provider.build_chat_model().model_name == "llama-3.1-8b-instant"


@pytest.mark.parametrize(
    "name, variable", [("groq", "API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY")]
)
def test_a_hosted_provider_without_its_key_fails_clearly(monkeypatch, name, variable):
    monkeypatch.setenv("LLM_PROVIDER", name)
    # Another provider's key is not a reason to start.
    for other, _ in provider.API_KEYS.values():
        monkeypatch.setenv(other, "" if other == variable else "test-key")

    with pytest.raises(ValueError, match=f"LLM_PROVIDER={name} needs {variable} "):
        provider.build_chat_model()


def test_unknown_provider_fails_clearly(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        provider.build_chat_model()


@pytest.mark.parametrize("name", ["chat", "stream_chat"])
def test_the_first_questions_at_once_share_one_model(monkeypatch, name):
    built = []

    def slow_build(json_mode=True):
        time.sleep(0.05)
        built.append(json_mode)
        return object()

    monkeypatch.setattr(tutor_model, "build_chat_model", slow_build)
    model = TutorModel()
    together = threading.Barrier(8)

    def first_question(_):
        together.wait()
        return getattr(model, name)

    with ThreadPoolExecutor(8) as students:
        models = list(students.map(first_question, range(8)))

    assert built == [name == "chat"]
    assert len({id(each) for each in models}) == 1


def test_reply_is_parsed_from_the_model_json():
    model = TutorModel(chat=FakeListChatModel(responses=['{"answer": "Um laço repete código.", "tooltip": ["for"]}']))

    reply = model.chat_with_model(Message(role="user", content="O que é um laço?"), [])

    assert reply.answer == "Um laço repete código."
    assert reply.tooltip == ["for"]


def test_a_reply_outside_the_schema_falls_back_to_plain_text():
    model = TutorModel(chat=FakeListChatModel(responses=["Um laço repete código."]))

    reply = model.chat_with_model(Message(role="user", content="O que é um laço?"), [])

    assert reply.answer == "Um laço repete código."
    assert reply.tooltip == []


def ask(response):
    return TutorModel(chat=FakeListChatModel(responses=[response])).ask(Message(role="user", content="?"), [])


HALF = '{"answer": "O for repete 3 vezes. Veja'


@pytest.mark.parametrize(
    "cut",
    ["{", '{"ans', HALF, HALF + '", "tooltip": ["while"', "```json\n" + HALF, "Aqui está:\n```json\n" + HALF],
)
def test_half_a_json_is_never_shown_nor_counted_as_a_reply(cut):
    # No stop reason here, as this model gives none.
    answer = ask(cut)

    assert not answer.parsed
    assert answer.reply.answer == NO_ANSWER


@pytest.mark.parametrize(
    "metadata, cut",
    [
        ({"done_reason": "length"}, True),
        ({"finish_reason": "MAX_TOKENS"}, True),
        ({"stop_reason": "max_tokens"}, True),
        ({"stop_reason": "model_context_window_exceeded"}, True),
        ({"stop_reason": "refusal"}, True),
        ({"finish_reason": "stop"}, False),
        ({"finish_reason": "STOP"}, False),
        ({"stop_reason": "end_turn"}, False),
        # The pieces of a stream before the last one.
        ({"done_reason": None}, False),
        ({}, False),
    ],
)
def test_the_reasons_that_mean_an_answer_is_not_whole(metadata, cut):
    assert tutor_model.was_cut(AIMessage(content="", response_metadata=metadata)) is cut


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "Aqui está:\n```json\n{}\n```", "```\n{}\n```\nBons estudos!"])
def test_a_whole_json_is_read_with_or_without_a_fence(wrap):
    # The code inside has a fence of its own, braces and a real line break.
    whole = '{"answer": "Um dicionário:\\n```python\nd = {\'a\': 1}\\n```", "tooltip": ["for"], "topic": "Dicionários"}'

    answer = ask(wrap.replace("{}", whole))

    assert answer.parsed
    assert answer.reply.answer == "Um dicionário:\n```python\nd = {'a': 1}\n```"
    assert answer.reply.tooltip == ["for"] and answer.reply.topic == "Dicionários"


def test_plain_text_with_json_in_an_example_is_kept():
    text = 'Um **JSON** guarda pares:\n```json\n{"nome": "Ana"}\n```'

    answer = ask(text)

    assert not answer.parsed
    assert answer.reply.answer == text


def test_the_question_text_reaches_the_prompt():
    seen = {}

    class Recorder(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            seen["prompt"] = messages[0].content
            return super()._call(messages, stop, run_manager, **kwargs)

    model = TutorModel(chat=Recorder(responses=['{"answer": "ok", "tooltip": []}']))
    model.chat_with_model(
        Message(role="user", content="O que é recursão?"),
        [Message(role="user", content="Oi"), Message(role="assistant", content="Olá!")],
    )

    assert "O que é recursão?" in seen["prompt"]
    assert "role=" not in seen["prompt"]
    assert "Humano:Oi" in seen["prompt"] and "Assistente:Olá!" in seen["prompt"]


def test_quick_replies_are_capped_at_three_and_topic_is_read():
    model = TutorModel(
        chat=FakeListChatModel(
            responses=['{"answer": "ok", "tooltip": ["a", " ", "b", "c", "d"], "topic": " Pilhas "}']
        )
    )

    reply = model.chat_with_model(Message(role="user", content="?"), [])

    assert reply.tooltip == ["a", "b", "c"]
    assert reply.topic == "Pilhas"


def test_a_reply_without_topic_or_quick_replies_still_parses():
    model = TutorModel(chat=FakeListChatModel(responses=['{"answer": "ok"}']))

    reply = model.chat_with_model(Message(role="user", content="?"), [])

    assert reply.tooltip == []
    assert reply.topic == ""


def test_the_prompt_carries_the_tester_rules():
    from src.infra.llm.prompt import instructions

    for rule in ("80 palavras", "um único conceito", "literal", "até 3 respostas rápidas", "tópico"):
        assert rule in instructions.lower() or rule in instructions


def test_the_prompt_asks_for_a_small_markdown_subset():
    from src.infra.llm.prompt import instructions

    assert "Markdown" in instructions
    assert "```python" in instructions
    assert "Não use títulos, tabelas, imagens, links nem HTML" in instructions


def test_a_markdown_answer_with_a_code_block_is_kept_as_is():
    answer = "Um **laço** repete código:\\n```python\\nfor i in range(3):\\n    print(i)\\n```"
    model = TutorModel(
        chat=FakeListChatModel(responses=['{"answer": "' + answer + '", "tooltip": [], "topic": "Laços"}'])
    )

    reply = model.chat_with_model(Message(role="user", content="?"), [])

    assert reply.answer == "Um **laço** repete código:\n```python\nfor i in range(3):\n    print(i)\n```"


def test_a_greeting_is_not_a_topic():
    from src.models.bot_reply import BotReply

    for topic in ["Boas-vindas", "Bem-vindo!", "Saudação", "Welcome"]:
        assert BotReply(answer="Olá!", topic=topic).topic == ""
    assert BotReply(answer="ok", topic="Bem-vindo ao Python").topic == "Bem-vindo ao Python"


def test_quick_replies_never_speak_for_the_student():
    from src.models.bot_reply import BotReply

    reply = BotReply(answer="Olá!", tooltip=["Oi", "Olá!", "Obrigado", "Variáveis", "Laços"])
    assert reply.tooltip == ["Variáveis", "Laços"]
    assert reply.without_echo("o que é um laço?").tooltip == ["Variáveis", "Laços"]
    assert reply.without_echo("Variáveis").tooltip == ["Laços"]


def test_format_placeholders_are_not_quick_replies_or_topics():
    from src.models.bot_reply import BotReply

    reply = BotReply(answer="ok", tooltip=["resposta rápida", "for"], topic="tópico")
    assert reply.tooltip == ["for"]
    assert reply.topic == ""


def test_an_answer_already_given_becomes_a_question():
    from src.models.bot_reply import REPEAT_ANSWER, BotReply

    history = [
        Message(role="user", content="IPC"),
        Message(role="assistant", content="O IPC mede a inflação mensal."),
    ]
    repeated = BotReply(answer="O IPC mede a inflação mensal. ", tooltip=["Variáveis"])
    assert repeated.without_repeat(history).answer == REPEAT_ANSWER
    assert repeated.without_repeat(history).tooltip == ["Variáveis"]
    # A second failure still asks to try again: nothing was explained the first time.
    failed = BotReply(answer=NO_ANSWER)
    assert failed.without_repeat([Message(role="assistant", content=NO_ANSWER)]).answer == NO_ANSWER
    fresh = BotReply(answer="Um laço repete código.")
    assert fresh.without_repeat(history).answer == "Um laço repete código."


def test_the_conversation_topic_reaches_the_prompt():
    seen = {}

    class Recorder(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            seen["prompt"] = messages[0].content
            return super()._call(messages, stop, run_manager, **kwargs)

    model = TutorModel(chat=Recorder(responses=['{"answer": "ok", "tooltip": []}', '{"answer": "ok", "tooltip": []}']))
    model.chat_with_model(Message(role="user", content="condição"), [], topic="Laços de repetição")
    assert "Assunto atual da conversa: Laços de repetição" in seen["prompt"]
    model.chat_with_model(Message(role="user", content="Oi"), [])
    assert "Assunto atual da conversa: nenhum ainda" in seen["prompt"]


@pytest.mark.parametrize(("metadata", "kept"), [({"done_reason": "stop"}, True), ({"done_reason": "length"}, False), ({}, False)])
def test_a_missing_last_brace_is_forgiven_only_when_the_model_ended_by_itself(metadata, kept):
    said = AIMessage(content='{"answer": "O for repete.", "tooltip": ["while"]', response_metadata=metadata)
    model = TutorModel(chat=GenericFakeChatModel(messages=iter([said])))

    answer = model.ask(Message(role="user", content="?"), [])

    assert answer.parsed is kept
    assert (answer.reply.answer == "O for repete.") is kept

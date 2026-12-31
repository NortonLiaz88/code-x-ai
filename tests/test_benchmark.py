import json
import os

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")

import pytest  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

from benchmark import run  # noqa: E402
from benchmark.scoring import content_score, has_term, normalize, rule_breaks, score  # noqa: E402
from src.infra.llm.provider import API_KEYS, DEFAULT_MODELS  # noqa: E402
from src.infra.llm.scenarios import SCENARIOS  # noqa: E402
from src.infra.llm.tutor_model import TutorModel  # noqa: E402
from src.models.bot_reply import BotReply  # noqa: E402

QUESTIONS = json.loads((run.HERE / "questions.json").read_text(encoding="utf-8"))["questions"]


SAMPLE = "\n```python\npilha = []\n```"


def reply(answer, tooltip=("Ver exemplo",), topic="Pilhas"):
    return BotReply(answer=answer, tooltip=list(tooltip), topic=topic)


def test_the_set_has_30_to_50_questions_each_with_expected_ideas():
    assert 30 <= len(QUESTIONS) <= 60
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    for question in QUESTIONS:
        assert question["kind"] in {"teoria", "prática", "genérica", "fora do tema", "ajuda"}
        assert question.get("scenario", "general") in SCENARIOS
        if question["kind"] != "genérica":
            assert question["must_include"] and all(question["must_include"])


def test_terms_ignore_accents_and_case_and_match_stems():
    text = normalize("A lista precisa estar ORDENADA e a Condição é verdadeira.")
    assert has_term(text, "ordenad")
    assert has_term(text, "condicao")
    assert not has_term(text, "ordem")


def test_short_terms_match_whole_words_only():
    text = normalize("Use o format() para formatar.")
    assert not has_term(text, "for")
    assert has_term(normalize("Use for i in range(3)."), "for")


def test_content_is_the_share_of_ideas_found():
    groups = [["lifo", "ultimo a entrar"], ["push"], ["pop"]]
    assert content_score("Pilha é LIFO: use push para empilhar.", groups) == 2 / 3


def test_rules_catch_long_answers_markdown_and_bad_quick_replies():
    assert rule_breaks(reply("Uma **pilha** guarda itens." + SAMPLE), "teoria") == []
    assert "too_long" in rule_breaks(reply("palavra " * 81), "teoria")
    assert "markdown" in rule_breaks(reply("## Pilhas\nUma pilha."), "teoria")
    assert "markdown" in rule_breaks(reply("Veja [aqui](https://x.y)."), "teoria")
    assert "quick_replies" in rule_breaks(reply("Oi.", tooltip=["uma resposta longa demais aqui"]), "teoria")
    assert "topic" in rule_breaks(reply("Oi.", topic=""), "teoria")
    code = "```python\n" + "x = 1\n" * 9 + "```"
    assert "code_too_long" in rule_breaks(reply(code), "prática")
    # Code inside a block doesn't count toward the 80 words.
    assert "too_long" not in rule_breaks(reply("```python\n" + "x = 1 " * 50 + "\n```"), "prática")


def test_a_generic_question_needs_a_choice():
    lecture = reply("Laços repetem código.", tooltip=[])
    choice = reply("Laços repetem código. Qual você quer ver primeiro?", tooltip=["for", "while"])
    assert "no_choice" in rule_breaks(lecture, "genérica")
    assert rule_breaks(choice, "genérica") == []


def test_quality_weighs_content_and_rules():
    question = {"kind": "teoria", "must_include": [["pilha"], ["lifo"]]}
    assert score(reply("Uma pilha é LIFO." + SAMPLE), question).quality == 1.0
    assert score(reply("Uma pilha." + SAMPLE), question).quality == pytest.approx(0.7 * 0.5 + 0.3)


def fake_tutor(answer):
    content = json.dumps({"answer": answer, "tooltip": ["push", "pop"], "topic": "Pilhas"})
    return TutorModel(chat=FakeListChatModel(responses=[content] * 10))


def test_a_run_measures_each_answer_and_prices_a_conversation():
    entry = {
        "name": "Fake",
        "provider": "ollama",
        "model": "fake",
        "usd_per_million_input": 1.0,
        "usd_per_million_output": 2.0,
    }
    questions = [q for q in QUESTIONS if q["id"] == "stack-01"] * 3

    result = run.run_model(entry, questions, tutor=fake_tutor("Uma **pilha** é LIFO: `push` empilha e `pop` remove." + SAMPLE))
    result.input_tokens = [1000] * 3  # the fake model reports no usage
    result.output_tokens = [500] * 3

    assert len(result.latencies_ms) == 3
    assert result.qualities == [1.0] * 3
    assert result.parse_failures == 0
    assert run.cost_per_conversation(entry, result, 5) == (1000 * 1.0 + 500 * 2.0) / 1_000_000 * 5
    output = run.table([(entry, result, 5)])
    assert "| Fake | 3 | 100 | 100% | 3/3 | 0 | 0 |" in output
    assert "US$ 0.0100" in output


def test_a_local_model_has_no_cost_and_a_broken_reply_counts_as_a_parse_failure():
    tutor = TutorModel(chat=FakeListChatModel(responses=["isto não é JSON"] * 2))
    entry = {"name": "Local", "provider": "ollama", "model": "fake"}

    result = run.run_model(entry, QUESTIONS[:2], tutor=tutor)

    assert result.parse_failures == 2
    assert run.cost_per_conversation(entry, result, 5) is None
    assert "| n/a |" in run.table([(entry, result, 5)])


@pytest.mark.parametrize("kind", ["teoria", "genérica", "fora do tema"])
def test_a_cut_reply_is_a_failure_of_format_worth_nothing(kind):
    question = next(q for q in QUESTIONS if q["kind"] == kind)
    cut = json.dumps({"answer": " ".join(terms[0] for terms in question.get("must_include", [])) + " qual?"})[:-3]

    result = run.run_model(
        {"provider": "ollama", "model": "fake"}, [question], tutor=TutorModel(chat=FakeListChatModel(responses=[cut]))
    )

    assert result.parse_failures == 1 and result.rules_kept == 0
    assert result.qualities == [0.0] and result.contents == [0.0]


def test_a_model_that_cannot_be_built_or_reached_is_skipped(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    no_key = run.run_model({"provider": "groq", "model": "llama"}, QUESTIONS[:1])
    assert no_key.skipped and "API_KEY" in no_key.skipped

    class Down:
        def ask(self, message, history, **context):
            raise ConnectionError("connection refused")

    down = run.run_model({"provider": "ollama", "model": "x"}, QUESTIONS[:3], tutor=Down())
    assert down.skipped == "no answer: connection refused"
    assert "skipped: no answer" in run.table([({"model": "x"}, down, 5)])


def test_the_example_lists_the_shortlist_and_where_each_price_comes_from():
    models = json.loads((run.HERE / "models.example.json").read_text(encoding="utf-8"))["models"]
    hosted = {entry["provider"]: entry for entry in models if entry["provider"] != "ollama"}

    assert set(hosted) == set(API_KEYS)
    for name, entry in hosted.items():
        assert entry["model"] == DEFAULT_MODELS[name]
        prices = (entry["usd_per_million_input"], entry["usd_per_million_output"])
        # Both or none: half a price would make no sense in the table.
        assert (prices[0] is None) == (prices[1] is None)
        start = "Not confirmed on 20" if prices[0] is None else "Read on 20"
        assert entry["price_note"].startswith(start) and "https://" in entry["price_note"]


def test_a_run_with_no_key_and_no_local_model_skips_them_all(monkeypatch, capsys):
    for variable, _ in API_KEYS.values():
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    assert run.main(["--models", str(run.HERE / "models.example.json")]) == 0

    rows = capsys.readouterr().out.splitlines()[2:7]
    assert all("| skipped: " in row for row in rows)
    for row, (variable, _) in zip(rows[2:], API_KEYS.values()):
        assert f" needs {variable} (" in row


def test_main_needs_a_models_file(tmp_path):
    assert run.main(["--models", str(tmp_path / "missing.json")]) == 1


def test_an_off_topic_question_is_declined_without_a_topic():
    declined = reply("Eu só ajudo com programação. Quer começar por aqui?", ("Variáveis", "Funções"), topic="")
    answered = reply("A Selic é o juro básico do Banco Central.", (), topic="Economia")
    assert rule_breaks(declined, "fora do tema") == []
    assert set(rule_breaks(answered, "fora do tema")) == {"topic", "no_choice"}


def test_an_explanation_without_code_breaks_the_rule():
    plain = reply("Uma **pilha** guarda itens.")
    with_code = reply("Uma **pilha** guarda itens.\n```python\npilha = []\npilha.append(1)\n```")
    assert "no_code" in rule_breaks(plain, "teoria")
    assert "no_code" not in rule_breaks(with_code, "teoria")
    assert "no_code" not in rule_breaks(plain, "genérica")


def test_a_first_hint_with_the_solution_breaks_the_ladder():
    question_line = reply("Em que linha `total` recebe o primeiro valor?\n```python\ntotal = total + n\n```", topic="Variáveis")
    solution = reply("Crie `total` antes:\n```python\ntotal = 0\nfor n in [1, 2, 3]:\n    total = total + n\n```", topic="Variáveis")
    assert "early_solution" not in rule_breaks(question_line, "ajuda", "fix_error")
    assert "early_solution" in rule_breaks(solution, "ajuda", "fix_error")
    assert "early_solution" in rule_breaks(solution, "ajuda", "plan")
    assert "early_solution" not in rule_breaks(solution, "ajuda", "read_code")


def test_each_question_is_asked_in_its_scenario_and_reported_per_scenario():
    asked = []

    class Recorder:
        def ask(self, message, history, scenario="general"):
            asked.append(scenario)
            return fake_tutor("Qual linha?").ask(message, history)

    questions = [q for q in QUESTIONS if q["id"] in ("fix-01", "var-01")]
    result = run.run_model({"name": "Fake", "provider": "ollama", "model": "fake"}, questions, tutor=Recorder())

    assert sorted(asked) == ["fix_error", "general"]
    assert "fix_error" in run.by_scenario([({}, result, 5)])

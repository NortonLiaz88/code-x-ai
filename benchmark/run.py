"""Runs the tutor benchmark against every configured model and prints a comparison.

    python -m benchmark.run                      # benchmark/models.json, all questions
    python -m benchmark.run --limit 5            # a quick check
    python -m benchmark.run --out results.json   # also save every answer for review

Each question is asked on its own, with the production prompt, like the first
message of a conversation.
"""

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from benchmark.scoring import CONTENT_WEIGHT, score
from src.infra.llm.provider import build_chat_model_for
from src.infra.llm.scenarios import GENERAL
from src.infra.llm.tutor_model import TutorModel
from src.models.session import Message

HERE = Path(__file__).parent


@dataclass
class ModelResult:
    name: str
    provider: str
    model: str
    skipped: Optional[str] = None
    latencies_ms: List[float] = field(default_factory=list)
    reply_chars: List[int] = field(default_factory=list)
    qualities: List[float] = field(default_factory=list)
    contents: List[float] = field(default_factory=list)
    rules_kept: int = 0
    parse_failures: int = 0
    errors: int = 0
    input_tokens: List[int] = field(default_factory=list)
    output_tokens: List[int] = field(default_factory=list)
    answers: List[dict] = field(default_factory=list)


def p95(values: List[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def cost_per_conversation(entry: dict, result: ModelResult, questions: int) -> Optional[float]:
    price_in, price_out = entry.get("usd_per_million_input"), entry.get("usd_per_million_output")
    if price_in is None or price_out is None or not result.input_tokens:
        return None
    per_question = (
        statistics.mean(result.input_tokens) * price_in + statistics.mean(result.output_tokens) * price_out
    ) / 1_000_000
    return per_question * questions


def run_model(entry: dict, questions: List[dict], tutor: Optional[TutorModel] = None) -> ModelResult:
    result = ModelResult(entry.get("name", entry["model"]), entry["provider"], entry["model"])
    if tutor is None:
        try:
            tutor = TutorModel(chat=build_chat_model_for(entry["provider"], entry["model"]))
        except ValueError as error:
            result.skipped = str(error)
            return result

    for index, question in enumerate(questions):
        started = time.perf_counter()
        try:
            answer = tutor.ask(
                Message(role="user", content=question["question"]), [], scenario=question.get("scenario", GENERAL)
            )
        except Exception as error:  # noqa: BLE001 - a broken model is a result, not a crash
            result.errors += 1
            result.answers.append({"id": question["id"], "error": str(error)})
            # Nothing answered the first question: the model isn't running.
            if index == 0:
                result.skipped = f"no answer: {error}"
                return result
            continue
        latency = (time.perf_counter() - started) * 1000
        scored = score(answer.reply, question)
        result.latencies_ms.append(latency)
        result.reply_chars.append(len(answer.reply.answer))
        result.qualities.append(scored.quality)
        result.contents.append(scored.content)
        result.rules_kept += not scored.breaks
        result.parse_failures += not answer.parsed
        result.input_tokens.append(answer.input_tokens)
        result.output_tokens.append(answer.output_tokens)
        result.answers.append(
            {
                "id": question["id"],
                "scenario": question.get("scenario", GENERAL),
                "quality": round(scored.quality, 2),
                "answer": answer.reply.answer,
                "quick_replies": answer.reply.tooltip,
                "topic": answer.reply.topic,
                "latency_ms": round(latency),
                "content": round(scored.content, 2),
                "rule_breaks": scored.breaks,
                "parsed": answer.parsed,
            }
        )
        print(f"  {result.name}: {index + 1}/{len(questions)}", file=sys.stderr, end="\r")
    print(file=sys.stderr)
    return result


def table(rows: List[tuple]) -> str:
    """The comparison as a Markdown table, one row per model."""
    header = (
        "| Model | Answers | Quality | Content | Rules kept | Parse fails | Errors "
        "| Latency median | Latency p95 | Median length | Cost/conversation |"
    )
    lines = [header, "|" + "---|" * (header.count("|") - 1)]
    for entry, result, questions in rows:
        if result.skipped:
            lines.append(f"| {result.name} | skipped: {result.skipped} |" + " |" * (header.count("|") - 3))
            continue
        answered = len(result.latencies_ms)
        cost = cost_per_conversation(entry, result, questions)
        lines.append(
            "| {name} | {answered} | {quality:.0f} | {content:.0f}% | {rules}/{answered} | {parse} | {errors} "
            "| {median:.1f} s | {p95:.1f} s | {chars} chars | {cost} |".format(
                name=result.name,
                answered=answered,
                quality=100 * statistics.mean(result.qualities),
                content=100 * statistics.mean(result.contents),
                rules=result.rules_kept,
                parse=result.parse_failures,
                errors=result.errors,
                median=statistics.median(result.latencies_ms) / 1000,
                p95=p95(result.latencies_ms) / 1000,
                chars=round(statistics.median(result.reply_chars)),
                cost="n/a" if cost is None else f"US$ {cost:.4f}",
            )
        )
    return "\n".join(lines)


def by_scenario(rows: List[tuple]) -> str:
    """Quality per scenario for each model, so a weak scenario doesn't hide in the average."""
    lines = []
    for _, result, _ in rows:
        scores: dict = {}
        for answer in result.answers:
            if "quality" in answer:
                scores.setdefault(answer["scenario"], []).append(answer["quality"])
        if scores:
            parts = [f"{name} {100 * statistics.mean(values):.0f} ({len(values)})" for name, values in scores.items()]
            lines.append(f"- {result.name}: " + ", ".join(parts))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--models", default=HERE / "models.json", type=Path)
    args.add_argument("--questions", default=HERE / "questions.json", type=Path)
    args.add_argument("--limit", type=int, help="ask only the first N questions")
    args.add_argument("--out", type=Path, help="save every answer as JSON")
    options = args.parse_args(argv)

    if not options.models.exists():
        print(f"{options.models} not found: copy benchmark/models.example.json to it.", file=sys.stderr)
        return 1
    config = json.loads(options.models.read_text(encoding="utf-8"))
    questions = json.loads(options.questions.read_text(encoding="utf-8"))["questions"][: options.limit]
    per_conversation = config.get("questions_per_conversation", 5)

    rows = []
    for entry in config["models"]:
        print(f"Asking {len(questions)} questions to {entry.get('name', entry['model'])}...", file=sys.stderr)
        rows.append((entry, run_model(entry, questions), per_conversation))

    print(table(rows))
    scenarios = by_scenario(rows)
    if scenarios:
        print("\nQuality per scenario (questions):\n" + scenarios)
    print(
        f"\nQuality = {CONTENT_WEIGHT:.0%} content (expected ideas found) + {1 - CONTENT_WEIGHT:.0%} prompt rules "
        "kept, out of 100. "
        f"Cost assumes {per_conversation} questions per conversation."
    )
    if options.out:
        options.out.write_text(
            json.dumps([result.__dict__ for _, result, _ in rows], ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

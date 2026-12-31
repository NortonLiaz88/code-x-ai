"""Scores one tutor reply against a benchmark question and the prompt's rules."""

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Sequence

from src.models.bot_reply import NO_ANSWER, BotReply

# The limits the prompt gives the model (src/infra/llm/prompt.py).
MAX_WORDS = 80
MAX_CODE_LINES = 8
MAX_QUICK_REPLIES = 3
MAX_QUICK_REPLY_WORDS = 4
MAX_TOPIC_WORDS = 3
# At the first step of the hint ladder the tutor may quote a line, never a solution.
MAX_FIRST_HINT_CODE_LINES = 2
LADDER_SCENARIOS = ("fix_error", "plan")

# Of the quality score, how much is content and how much is following the rules.
CONTENT_WEIGHT = 0.7

_FORBIDDEN_MARKDOWN = [
    re.compile(r"^\s{0,3}#{1,6}\s", re.MULTILINE),  # headings
    re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE),  # tables
    re.compile(r"!?\[[^\]]*\]\([^)]*\)"),  # links and images
    re.compile(r"</?[a-zA-Z][^>]*>"),  # HTML
]
_CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def normalize(text: str) -> str:
    """Lowercase without accents, so 'Condição' and 'condicao' match."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def has_term(text: str, term: str) -> bool:
    term = normalize(term)
    if not re.match(r"\w", term):
        return term in text
    # Short terms (for, if, 0) must be whole words; longer ones are stems.
    end = r"(?!\w)" if len(term) <= 3 else ""
    return re.search(r"(?<!\w)" + re.escape(term) + end, text) is not None


def content_score(answer: str, must_include: Sequence[Sequence[str]]) -> float:
    """Share of the expected ideas the answer mentions."""
    if not must_include:
        return 1.0
    text = normalize(answer)
    found = sum(1 for group in must_include if any(has_term(text, term) for term in group))
    return found / len(must_include)


def rule_breaks(reply: BotReply, kind: str, scenario: str = "") -> List[str]:
    """The prompt rules this reply breaks; an empty list means it follows all of them."""
    breaks = []
    prose = _CODE_BLOCK.sub(" ", reply.answer)
    if len(prose.split()) > MAX_WORDS:
        breaks.append("too_long")
    if any(len(block.strip().splitlines()) > MAX_CODE_LINES for block in _CODE_BLOCK.findall(reply.answer)):
        breaks.append("code_too_long")
    if any(pattern.search(prose) for pattern in _FORBIDDEN_MARKDOWN):
        breaks.append("markdown")
    if len(reply.tooltip) > MAX_QUICK_REPLIES or any(
        len(item.split()) > MAX_QUICK_REPLY_WORDS for item in reply.tooltip
    ):
        breaks.append("quick_replies")
    if kind == "fora do tema":
        # Off-topic: no subject to name, and quick replies lead back to programming.
        if reply.topic:
            breaks.append("topic")
        if not reply.tooltip:
            breaks.append("no_choice")
    elif not reply.topic or len(reply.topic.split()) > MAX_TOPIC_WORDS:
        breaks.append("topic")
    # Explaining a concept always comes with a code sample.
    if kind in ("teoria", "prática") and not _CODE_BLOCK.search(reply.answer):
        breaks.append("no_code")
    # Fixing an error or planning starts with a question, not the answer.
    if scenario in LADDER_SCENARIOS and any(
        len(block.strip().splitlines()) > MAX_FIRST_HINT_CODE_LINES for block in _CODE_BLOCK.findall(reply.answer)
    ):
        breaks.append("early_solution")
    # A generic question should be met with a choice, not a lecture.
    if kind == "genérica" and (len(reply.tooltip) < 2 or "?" not in reply.answer):
        breaks.append("no_choice")
    return breaks


@dataclass
class Score:
    content: float
    breaks: List[str]

    @property
    def rules(self) -> float:
        return 0.0 if self.breaks else 1.0

    @property
    def quality(self) -> float:
        return CONTENT_WEIGHT * self.content + (1 - CONTENT_WEIGHT) * self.rules


def score(reply: BotReply, question: dict) -> Score:
    # Cut or unreadable: the student got nothing, whatever the question asks for.
    if reply.answer == NO_ANSWER:
        return Score(content=0.0, breaks=["no_answer"])
    return Score(
        content=content_score(reply.answer, question.get("must_include", [])),
        breaks=rule_breaks(reply, question.get("kind", ""), question.get("scenario", "")),
    )

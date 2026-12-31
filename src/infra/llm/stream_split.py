"""Splits a streamed tutor reply into the answer text and the metadata after the marker."""

import json
from typing import Optional, Tuple

from src.infra.llm.prompt import META_MARKER
from src.models.bot_reply import NO_ANSWER, BotReply


class MetaSplitter:
    """Feed it model chunks; it returns the answer text that is safe to show.

    Text that could be the start of the marker is held back until the next
    chunk shows whether it is, so the marker never reaches the student.
    """

    def __init__(self, marker: str = META_MARKER):
        self.marker = marker
        self.pending = ""
        self.answer = ""
        self.meta: Optional[str] = None

    def feed(self, chunk: str) -> str:
        if self.meta is not None:
            self.meta += chunk
            return ""
        self.pending += chunk
        index = self.pending.find(self.marker)
        if index >= 0:
            text = self.pending[:index]
            self.meta = self.pending[index + len(self.marker):]
            self.pending = ""
            return self._emit(text)
        keep = self._partial_marker_length()
        text, self.pending = self.pending[: len(self.pending) - keep], self.pending[len(self.pending) - keep:]
        return self._emit(text)

    def finish(self) -> str:
        """Flush what is left once the model stops; returns the last answer text."""
        text, self.pending = self.pending, ""
        return self._emit(text)

    def reply(self) -> BotReply:
        tooltip, topic = parse_meta(self.meta)
        answer = self.answer.strip() or NO_ANSWER
        return BotReply(answer=answer, tooltip=tooltip, topic=topic)

    def _emit(self, text: str) -> str:
        self.answer += text
        return text

    def _partial_marker_length(self) -> int:
        for size in range(min(len(self.marker) - 1, len(self.pending)), 0, -1):
            if self.pending.endswith(self.marker[:size]):
                return size
        return 0


def parse_meta(raw: Optional[str]) -> Tuple[list, str]:
    """Reads {"tooltip": [...], "topic": "..."}; anything unreadable gives no quick replies."""
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1]) if start >= 0 and end > start else {}
    # RecursionError: lists inside lists, thousands of them.
    except (ValueError, RecursionError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    tooltip = data.get("tooltip") if isinstance(data.get("tooltip"), list) else []
    topic = data.get("topic") if isinstance(data.get("topic"), str) else ""
    return tooltip, topic

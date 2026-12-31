import logging
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Tuple

from fastapi.concurrency import run_in_threadpool

from src.infra.llm.provider import model_info
from src.infra.llm.scenarios import GENERAL, classify
from src.infra.llm.subjects import classify_subject, redirect_answer, redirect_to
from src.infra.repository.session_repository import SessionRepository
from src.models.bot_reply import BotReply
from src.models.session import Message, Session

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    history: List[Message]
    existing: Optional[Session]
    scenario: str
    scenario_start: int
    subject: Optional[str] = None
    # Another agent's subject when the question belongs there.
    redirect: Optional[str] = None

    @property
    def scenario_history(self) -> List[Message]:
        return self.history[self.scenario_start :]


class ChatService:
    def __init__(self, model_wrapper):
        self.model_wrapper = model_wrapper

    async def handle_message(
        self, session_id: str, message: Message, scenario: Optional[str] = None, subject: Optional[str] = None
    ):
        turn = self._start_turn(session_id, message, scenario, subject)
        if turn.redirect:
            bot_reply = self._redirect(turn)
        else:
            # In a thread, so other students are served while the model writes.
            reply = await run_in_threadpool(
                self.model_wrapper.chat_with_model, message, turn.history, **self._context(turn)
            )
            bot_reply = self._clean(reply, message, turn.history)
        self._finish_turn(session_id, turn.existing, bot_reply)
        return self._payload(bot_reply, turn)

    async def handle_message_stream(
        self, session_id: str, message: Message, scenario: Optional[str] = None, subject: Optional[str] = None
    ) -> AsyncIterator[Tuple[str, dict]]:
        """Yields ("delta", {"text"}) while the tutor writes, then ("done", reply with provider and model)."""
        turn = self._start_turn(session_id, message, scenario, subject)
        if turn.redirect:
            reply = self._redirect(turn)
            self._finish_turn(session_id, turn.existing, reply)
            yield "delta", {"text": reply.answer}
            yield "done", self._payload(reply, turn)
            return
        async for kind, value in self.model_wrapper.stream_with_model(message, turn.history, **self._context(turn)):
            if kind == "delta":
                yield "delta", {"text": value}
            else:
                # The app swaps the streamed text for this final answer.
                reply = self._clean(value, message, turn.history)
                self._finish_turn(session_id, turn.existing, reply)
                yield "done", self._payload(reply, turn)

    @staticmethod
    def _payload(reply: BotReply, turn: Turn) -> dict:
        return {
            **reply.model_dump(),
            "scenario": turn.scenario,
            "subject": turn.subject,
            "suggested_subject": turn.redirect,
            **model_info(),
        }

    @staticmethod
    def _redirect(turn: Turn) -> BotReply:
        # No model call: the student is sent to the agent that owns the subject.
        return BotReply(answer=redirect_answer(turn.redirect), tooltip=[], topic="")

    @classmethod
    def _context(cls, turn: Turn) -> dict:
        return {
            "topic": cls._topic(turn.existing),
            "scenario": turn.scenario,
            "scenario_history": turn.scenario_history,
            "subject": turn.subject,
        }

    @staticmethod
    def _topic(existing: Optional[Session]) -> str:
        # The conversation's subject keeps the tutor from drifting to another one.
        return (existing.topic or "") if existing else ""

    @staticmethod
    def _clean(reply: BotReply, message: Message, history: List[Message]) -> BotReply:
        return reply.without_echo(message.content).without_repeat(history)

    @staticmethod
    def pick_scenario(existing: Optional[Session], message: Message, requested: Optional[str]) -> Tuple[str, int]:
        """The student's pick wins; otherwise a specific scenario sticks for the
        conversation, and a free-question one is re-read from each message."""
        count = len(existing.messages) if existing else 0
        current = existing.scenario if existing else None
        start = existing.scenario_start if existing else 0
        if requested:
            return (requested, start) if requested == current else (requested, count)
        if current and current != GENERAL:
            return current, start
        picked = classify(message.content)
        return (picked, start) if picked == current else (picked, count)

    @staticmethod
    def pick_subject(
        existing: Optional[Session], message: Message, requested: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        """The conversation's subject and, when the message belongs to another
        agent, that agent. The student's pick wins; a subject read from the
        first messages then sticks."""
        subject = requested or (existing.subject if existing else None)
        if subject:
            return subject, redirect_to(subject, message.content)
        return classify_subject(message.content), None

    @classmethod
    def _start_turn(
        cls,
        session_id: str,
        message: Message,
        requested: Optional[str] = None,
        requested_subject: Optional[str] = None,
    ) -> Turn:
        session = Session(id=session_id)
        existing = SessionRepository.get_session(session_id=session.id)
        if not existing:
            SessionRepository.create_session(session.model_dump())
        else:
            session.messages = existing.messages

        scenario, start = cls.pick_scenario(existing, message, requested)
        subject, redirect = cls.pick_subject(existing, message, requested_subject)
        updates = {}
        if not existing or (scenario, start) != (existing.scenario, existing.scenario_start):
            updates.update({"scenario": scenario, "scenario_start": start})
        if subject and subject != (existing.subject if existing else None):
            updates["subject"] = subject
        if updates:
            SessionRepository.update_session(session_id, updates)

        # The question goes in the prompt on its own; history is what came before it.
        history = list(session.messages)
        SessionRepository.push_message(session_id, message)
        return Turn(
            history=history,
            existing=existing,
            scenario=scenario,
            scenario_start=start,
            subject=subject,
            redirect=redirect,
        )

    @staticmethod
    def _finish_turn(session_id: str, existing: Optional[Session], bot_reply: BotReply) -> None:
        logger.debug("Tutor reply for session %s: %s", session_id, bot_reply)
        bot_message = Message(role="assistant", content=bot_reply.answer, tooltip=bot_reply.tooltip)
        SessionRepository.push_message(session_id, bot_message)
        # The first topic names the conversation, so history can be grouped by it.
        if bot_reply.topic and not (existing and existing.topic):
            SessionRepository.update_session(session_id, {"topic": bot_reply.topic})

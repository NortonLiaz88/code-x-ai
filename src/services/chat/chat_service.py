import logging
from typing import AsyncIterator, List, Optional, Tuple

from src.infra.llm.provider import model_info
from src.infra.repository.session_repository import SessionRepository
from src.models.bot_reply import BotReply
from src.models.session import Message, Session

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, model_wrapper):
        self.model_wrapper = model_wrapper

    async def handle_message(self, session_id: str, message: Message):
        history, existing = self._start_turn(session_id, message)
        bot_reply = self._clean(self.model_wrapper.chat_with_model(message, history, topic=self._topic(existing)), message, history)
        self._finish_turn(session_id, existing, bot_reply)
        return {**bot_reply.model_dump(), **model_info()}

    async def handle_message_stream(self, session_id: str, message: Message) -> AsyncIterator[Tuple[str, dict]]:
        """Yields ("delta", {"text"}) while the tutor writes, then ("done", reply with provider and model)."""
        history, existing = self._start_turn(session_id, message)
        async for kind, value in self.model_wrapper.stream_with_model(
            message, history, topic=self._topic(existing)
        ):
            if kind == "delta":
                yield "delta", {"text": value}
            else:
                # The app swaps the streamed text for this final answer.
                reply = self._clean(value, message, history)
                self._finish_turn(session_id, existing, reply)
                yield "done", {**reply.model_dump(), **model_info()}

    @staticmethod
    def _topic(existing: Optional[Session]) -> str:
        # The conversation's subject keeps the tutor from drifting to another one.
        return (existing.topic or "") if existing else ""

    @staticmethod
    def _clean(reply: BotReply, message: Message, history: List[Message]) -> BotReply:
        return reply.without_echo(message.content).without_repeat(history)

    @staticmethod
    def _start_turn(session_id: str, message: Message) -> Tuple[List[Message], Optional[Session]]:
        session = Session(id=session_id)
        existing = SessionRepository.get_session(session_id=session.id)
        if not existing:
            SessionRepository.create_session(session.model_dump())
        else:
            session.messages = existing.messages

        # The question goes in the prompt on its own; history is what came before it.
        history = list(session.messages)
        SessionRepository.push_message(session_id, message)
        return history, existing

    @staticmethod
    def _finish_turn(session_id: str, existing: Optional[Session], bot_reply: BotReply) -> None:
        logger.debug("Tutor reply for session %s: %s", session_id, bot_reply)
        bot_message = Message(role="assistant", content=bot_reply.answer, tooltip=bot_reply.tooltip)
        SessionRepository.push_message(session_id, bot_message)
        # The first topic names the conversation, so history can be grouped by it.
        if bot_reply.topic and not (existing and existing.topic):
            SessionRepository.update_session(session_id, {"topic": bot_reply.topic})

import logging

from src.infra.repository.session_repository import SessionRepository
from src.models.session import Message, Session

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, model_wrapper):
        self.model_wrapper = model_wrapper

    async def handle_message(self, session_id: str, message: Message):
        session = Session(id=session_id)
        session_exists = SessionRepository.get_session(session_id=session.id)
        if not session_exists:
            SessionRepository.create_session(session.model_dump())
        else:
            session.messages = session_exists.messages

        # The question goes in the prompt on its own; history is what came before it.
        history = list(session.messages)
        SessionRepository.push_message(session_id, message)
        bot_reply = self.model_wrapper.chat_with_model(message, history)
        logger.debug("Tutor reply for session %s: %s", session_id, bot_reply)
        bot_message = Message(role="assistant", content=bot_reply.answer, tooltip=bot_reply.tooltip)
        SessionRepository.push_message(session_id, bot_message)
        # The first topic names the conversation, so history can be grouped by it.
        if bot_reply.topic and not (session_exists and session_exists.topic):
            SessionRepository.update_session(session_id, {"topic": bot_reply.topic})

        return bot_reply.model_dump()

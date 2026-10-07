import logging
from fastapi import APIRouter
from src.models.session import Message
from src.infra.groc.groc_adapter import GroqModelWrapper
from src.infra.repository.session_repository import SessionRepository
from src.models.session import Session
# from src.services.utils.chat_instruction import chat_base

class ChatService:
    def __init__(self, model_wrapper):
        self.model_wrapper = model_wrapper

    async def handle_message(self, session_id: str, message: Message):
        session = Session(id=session_id)
        session_exists = SessionRepository.get_session(session_id=session.id)
        if not session_exists:
            # base_message = Message(role="system", content=chat_base["content"])
            # session.messages.append(base_message)
            print(f"Chat service Message {session.messages}")
            print("PAROU AWU")

            SessionRepository.create_session(session.model_dump())

        else:
            session.messages = session_exists.messages

        session.messages.append(message)
        print(f"Chat service Message {session.messages}")
        # session_json = session.getBotContent()
        bot_reply = self.model_wrapper.chat_with_model(message, session.messages)
        print(f"BOT RESPONSE {bot_reply}")
        bot_message = Message(role="assistant", content=bot_reply.answer, tooltip=bot_reply.tooltip)
        SessionRepository.push_message(session_id, bot_message)

        return bot_reply.model_dump()
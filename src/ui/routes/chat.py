import json
import logging
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.infra.llm.scenarios import Scenario
from src.infra.llm.subjects import Subject
from src.infra.llm.tutor_model import TutorModel
from src.models.session import Message
from src.services.chat.chat_service import ChatService

logger = logging.getLogger(__name__)

router = APIRouter()
model_wrapper = TutorModel()

# Room for a question with a whole exercise's code pasted in it.
MAX_MESSAGE_CHARS = 4000


class ChatRequest(BaseModel):
    message: str = Field(max_length=MAX_MESSAGE_CHARS)
    session_id: str
    # Picked by the student; when absent the tutor reads it from the message.
    scenario: Optional[Scenario] = None
    # The subject agent the student opened; when absent the tutor reads it from the message.
    subject: Optional[Subject] = None


@router.post("/response")
async def message(request: ChatRequest):
    service = ChatService(model_wrapper=model_wrapper)
    message = Message(role="user", content=request.message)
    response = await service.handle_message(
        session_id=request.session_id, message=message, scenario=request.scenario, subject=request.subject
    )
    return {"messages": [response]}


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/response/stream")
async def message_stream(request: ChatRequest):
    """Server-sent events: `delta` with answer text, then `done` with the full reply, or `error`."""
    service = ChatService(model_wrapper=model_wrapper)
    message = Message(role="user", content=request.message)

    async def events():
        try:
            async for event, data in service.handle_message_stream(
                session_id=request.session_id, message=message, scenario=request.scenario, subject=request.subject
            ):
                yield sse(event, data)
        except Exception:
            logger.exception("Streaming reply failed for session %s", request.session_id)
            yield sse("error", {"message": "Não consegui gerar uma resposta agora. Tente de novo."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

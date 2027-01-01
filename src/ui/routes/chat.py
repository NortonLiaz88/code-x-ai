import json
import logging
from typing import Annotated, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, BeforeValidator, Field

from src.infra.llm.scenarios import Scenario
from src.infra.llm.subjects import Subject
from src.infra.llm.tutor_model import TutorModel
from src.models.bot_reply import NO_ANSWER
from src.models.session import Message
from src.models.text import whole_characters
from src.services.chat.chat_service import ChatService

logger = logging.getLogger(__name__)

router = APIRouter()
model_wrapper = TutorModel()

# Room for a question with a whole exercise's code pasted in it.
MAX_MESSAGE_CHARS = 4000
MAX_SESSION_ID_CHARS = 64


class ChatRequest(BaseModel):
    message: Annotated[str, Field(max_length=MAX_MESSAGE_CHARS), BeforeValidator(whole_characters)]
    # The API sends the chat's UUID.
    session_id: Annotated[str, Field(min_length=1, max_length=MAX_SESSION_ID_CHARS)]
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
    # Plain ASCII: a stream may cut an emoji in two, and half of one can only
    # travel escaped. The API puts the halves together again.
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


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
            yield sse("error", {"message": NO_ANSWER})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

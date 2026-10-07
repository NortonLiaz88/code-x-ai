import logging
from fastapi import APIRouter
from pydantic import BaseModel
from src.models.session import Message
from src.infra.groc.groc_adapter import GroqModelWrapper
from src.services.chat.chat_service import ChatService

router = APIRouter()
model_wrapper = GroqModelWrapper()

class ChatRequest(BaseModel):
    message: str
    session_id: str
   

@router.post("/response")
async def message(request: ChatRequest):
    service = ChatService(model_wrapper=model_wrapper)
    message = Message(role="user", content=request.message)
    response = await service.handle_message(session_id=request.session_id, message=message)
    return {"messages":  [response]}

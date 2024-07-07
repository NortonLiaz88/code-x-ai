import logging
from fastapi import ApiRouter
from src.model.message import Message
from groc_adapter import GroqModelWrapper

router = ApiRouter()
model_wrapper = GroqModelWrapper()

@router.post("/response")
async def message(message: Message):
    logging.info(message)
    response = model_wrapper.chat_with_model(message.message)
    return {"messages":  [response]}

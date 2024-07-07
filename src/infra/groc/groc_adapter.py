import os
import logging
import json
from pydantic import BaseModel
from groq import Groq
from src.model.bot_reply import BotReply
from src.model.session import Message
from typing import List

    
class GroqModelWrapper:
    def __init__(self):
        logging.basicConfig(level=logging.INFO)
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"),)

    def chat_with_model(self, session_messages: List[Message]):

        chat_completion = self.client.chat.completions.create(
            messages=session_messages,
            model="mixtral-8x7b-32768",
            temperature=0,
            max_tokens=150,
            stream=False,
        )
        
        data = json.loads(chat_completion.choices[0].message.content)
        response = BotReply(**data)
        return response


if __name__ == "__main__":
    model_wrapper = GroqModelWrapper()
    model_wrapper.main()
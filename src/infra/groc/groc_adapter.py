import datetime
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
        self.client = Groq(api_key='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')

    def chat_with_model(self, session_messages: List[Message]):
        try:
            chat_completion = self.client.chat.completions.create(
                messages=session_messages,
                model="mixtral-8x7b-32768",
                temperature=0.2,
                stream=False,
            )
            raw_data = chat_completion.choices[0].message.content
            logging.info(f"Raw data received: {raw_data}")
            data = json.loads(raw_data)
            print(f"Data {data}")
            
            # Convert 'tooltip' from object to a list of formatted strings
            if 'tooltip' in data and isinstance(data['tooltip'], dict):
                tooltip_list = [f"{key}: {value}" for key, value in data['tooltip'].items()]
                data['tooltip'] = tooltip_list
            else:
                data['tooltip'] = []
            logging.info(f"Parsed data: {data}")
            response = BotReply(**data)
            return response
        except json.JSONDecodeError as e:
            logging.error(f"JSON decoding failed: {e}")
            # Optionally return a default response or handle the error as needed
        except Exception as e:
            logging.error(f"Unexpected error: {e}")

if __name__ == "__main__":
    model_wrapper = GroqModelWrapper()
    model_wrapper.main()

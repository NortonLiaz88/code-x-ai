import os
import logging
import json
from pydantic import BaseModel
from groq import Groq
from src.models.bot_reply import BotReply
from src.models.session import Message
from langchain_groq import ChatGroq
from typing import List

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from src.models.bot_reply import parser
from src.infra.groc.utils.chat_instruction import instructions
from langchain_core.output_parsers import JsonOutputParser

import os




class GroqModelWrapper:

    @staticmethod
    def parse_history(messages: list):
        history = ""
        for message in messages:
            if message.role == "assistant":
                history += "Assistente:"+message.content + "\n"
            else:
                history += "Humano:"+message.content + "\n"
        return history


    chat = ChatGroq(
        temperature=0.2,
        model="llama3-70b-8192",
        # model='mixtral-8x7b-32768',
        api_key=os.getenv('API_KEY')
    )
    template_name = "code_completion_exercise"

    @classmethod
    def chat_with_model(cls, message:str, session_messages: List[Message]):
   
        prompt = PromptTemplate(template=instructions, input_variables=['user_question', 'history'], partial_variables={"format_instructions": parser.get_format_instructions()})
        chain = prompt | cls.chat | parser
        parsed_history = cls.parse_history(session_messages)
        try:
            output = chain.invoke({"user_question": message,"history": parsed_history})
            print(output)
            return output
        except Exception as e:
            print(dir(e))
            data = json.loads(e.llm_output)
            response = BotReply(**data)
            return response
            # return BotReply(content=e.llm_output)

# class GroqModelWrapper:
#     def __init__(self):
#         logging.basicConfig(level=logging.INFO)
#         self.llm = ChatGroq(
#         temperature=0.4,
#         model="mixtral-8x7b-32768",
#         api_key=os.environ.get("GROQ_API_KEY"))
    

    
#     def chat_with_model(self, session_messages: List[Message]):
        
#         chat_completion = self.client.chat.completions.create(
#             messages=session_messages,
#             model="mixtral-8x7b-32768",
#             temperature=0,
#             max_tokens=150,
#             stream=False,
#         )
        
#         data = json.loads(chat_completion.choices[0].message.content)
#         response = BotReply(**data)
#         return response


# if __name__ == "__main__":
#     model_wrapper = GroqModelWrapper()
#     model_wrapper.main()
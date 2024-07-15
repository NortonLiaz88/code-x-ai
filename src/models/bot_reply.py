from pydantic import BaseModel
from typing import Optional, List, Literal
from pydantic import BaseModel, Field
from datetime import datetime
from langchain.output_parsers import PydanticOutputParser


class BotReply(BaseModel):
    answer: str = Field(description="Sua resposta à pergunta do usuário.")
    tooltip: Optional[List[Literal["while",
    "for",
    "do-while",
    "if-else",
    "funções",
    "variáveis",
    "arrays",
    "objetos",
    "classes",
    "métodos",
    "recursão",
    "algoritmos de ordenação",
    "estruturas de dados",
    "padrões de design"]]] = Field([], description="Lista de sugestões que o usuário pode usar para responder a sua pergunta, estas sugestões devem ser dadas sempre que o usuário fizer uma pergunta ou interação sem especificar um contéudo ou linguagem de programação. Exemplos de sugestões: [while, for, do-while]")

parser = PydanticOutputParser(pydantic_object=BotReply)


from typing import List

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, field_validator

MAX_QUICK_REPLIES = 3


class BotReply(BaseModel):
    answer: str = Field(description="Sua resposta à pergunta do usuário, curta e literal.")
    tooltip: List[str] = Field(
        default_factory=list,
        description=(
            "Até 3 respostas rápidas curtas (no máximo 4 palavras cada) que o usuário pode tocar "
            "para continuar, por exemplo [while, for, do-while]. Lista vazia quando não houver."
        ),
    )
    topic: str = Field(
        default="",
        description="O assunto da conversa em 1 a 3 palavras, por exemplo 'Laços de repetição'.",
    )

    @field_validator("tooltip", mode="before")
    @classmethod
    def keep_three_quick_replies(cls, value):
        if not value:
            return []
        replies = [str(item).strip() for item in value if str(item).strip()]
        return replies[:MAX_QUICK_REPLIES]

    @field_validator("topic", mode="before")
    @classmethod
    def clean_topic(cls, value):
        return str(value or "").strip()


parser = PydanticOutputParser(pydantic_object=BotReply)

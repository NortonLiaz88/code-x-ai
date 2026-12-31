from typing import List

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, field_validator

from src.models.session import Message
from src.models.text import whole_characters

MAX_QUICK_REPLIES = 3

# A greeting is not a subject. The first topic names the conversation for
# good, so one of these would title it "Boas-vindas" in the app and history.
_GREETING_TOPICS = {
    "boas-vindas", "boas vindas", "bem-vindo", "bem vindo", "bem-vinda", "bem vinda",
    "saudação", "saudações", "saudacao", "cumprimento", "cumprimentos",
    "olá", "ola", "oi", "apresentação", "introdução", "conversa", "geral",
    "welcome", "greeting", "greetings", "hello", "introduction",
}


# Small talk the student would say, never a next step about programming.
_SMALL_TALK = {
    "oi", "olá", "ola", "oie", "e aí", "eai", "bom dia", "boa tarde", "boa noite",
    "tudo bem", "tudo bem?", "obrigado", "obrigada", "valeu", "tchau", "até mais",
    "hi", "hello", "thanks", "bye",
    # Placeholders from the format instructions that the model sometimes copies.
    "resposta rápida", "resposta rapida", "respostas rápidas", "tópico", "topico",
}


REPEAT_ANSWER = "Já expliquei isso acima. O que você quer saber agora?"
# What the student reads when there is no whole answer to show.
NO_ANSWER = "Não consegui gerar uma resposta agora. Tente de novo."


def _plain(text: str) -> str:
    return " ".join(str(text).lower().strip(" .!?,;").split())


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

    @field_validator("answer", mode="after")
    @classmethod
    def whole_answer(cls, value: str) -> str:
        return whole_characters(value)

    @field_validator("tooltip", mode="before")
    @classmethod
    def keep_three_quick_replies(cls, value):
        if not value:
            return []
        replies = [whole_characters(str(item)).strip() for item in value]
        replies = [reply for reply in replies if reply]
        replies = [reply for reply in replies if _plain(reply) not in _SMALL_TALK]
        return replies[:MAX_QUICK_REPLIES]

    def without_repeat(self, history: List[Message]) -> "BotReply":
        """Swaps an answer the tutor already gave in this conversation for a
        question, so a student who taps the same thing is not stuck in a loop."""
        given = {_plain(m.content) for m in history if m.role == "assistant"}
        # "Try again" explained nothing, so it may come twice.
        if self.answer == NO_ANSWER or _plain(self.answer) not in given:
            return self
        return self.model_copy(update={"answer": REPEAT_ANSWER})

    def without_echo(self, question: str) -> "BotReply":
        """Drops quick replies that repeat what the student just sent: tapping
        one would send the same message again, as if the tutor spoke for them."""
        asked = _plain(question)
        return self.model_copy(update={"tooltip": [r for r in self.tooltip if _plain(r) != asked]})

    @field_validator("topic", mode="before")
    @classmethod
    def clean_topic(cls, value):
        topic = whole_characters(str(value or "")).strip()
        if topic.strip(" .!").lower() in _GREETING_TOPICS or _plain(topic) in {"tópico", "topico"}:
            return ""
        return topic


parser = PydanticOutputParser(pydantic_object=BotReply)

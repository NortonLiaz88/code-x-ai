import json
import logging
from typing import AsyncIterator, List, Optional, Tuple, Union

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from src.infra.llm.prompt import instructions, stream_instructions
from src.infra.llm.provider import build_chat_model
from src.infra.llm.stream_split import MetaSplitter
from src.models.bot_reply import BotReply, parser
from src.models.session import Message

logger = logging.getLogger(__name__)


class TutorModel:
    """Sends a student's question and the session history to the configured model."""

    def __init__(self, chat: Optional[BaseChatModel] = None, stream_chat: Optional[BaseChatModel] = None):
        # Built on first use so importing the app never needs a running model.
        self._chat = chat
        self._stream_chat = stream_chat

    @property
    def chat(self) -> BaseChatModel:
        if self._chat is None:
            self._chat = build_chat_model()
        return self._chat

    @property
    def stream_chat(self) -> BaseChatModel:
        # Streaming writes plain Markdown first, so it cannot run in JSON mode.
        if self._stream_chat is None:
            self._stream_chat = build_chat_model(json_mode=False)
        return self._stream_chat

    @staticmethod
    def parse_history(messages: List[Message]) -> str:
        history = ""
        for message in messages:
            if message.role == "assistant":
                history += "Assistente:" + message.content + "\n"
            else:
                history += "Humano:" + message.content + "\n"
        return history

    def chat_with_model(self, message: Message, session_messages: List[Message]) -> BotReply:
        prompt = PromptTemplate(
            template=instructions,
            input_variables=["user_question", "history"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        chain = prompt | self.chat | parser
        try:
            return chain.invoke(
                {"user_question": message.content, "history": self.parse_history(session_messages)}
            )
        except OutputParserException as error:
            logger.warning("Model reply did not match the schema: %s", error)
            return self.reply_from_raw(error.llm_output)

    @staticmethod
    def reply_from_raw(raw: Optional[str]) -> BotReply:
        """Salvage a reply the parser rejected: use its JSON if it has an answer, else the plain text."""
        text = (raw or "").strip()
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("answer"), str):
            tooltip = data.get("tooltip")
            topic = data.get("topic")
            return BotReply(
                answer=data["answer"],
                tooltip=tooltip if isinstance(tooltip, list) else [],
                topic=topic if isinstance(topic, str) else "",
            )
        return BotReply(answer=text or "Não consegui gerar uma resposta agora. Tente de novo.", tooltip=[])

    async def stream_with_model(
        self, message: Message, session_messages: List[Message]
    ) -> AsyncIterator[Tuple[str, Union[str, BotReply]]]:
        """Yields ("delta", text) while the model writes, then ("done", BotReply)."""
        prompt = PromptTemplate(template=stream_instructions, input_variables=["user_question", "history"])
        chain = prompt | self.stream_chat
        splitter = MetaSplitter()
        async for chunk in chain.astream(
            {"user_question": message.content, "history": self.parse_history(session_messages)}
        ):
            text = splitter.feed(chunk.content if isinstance(chunk.content, str) else "")
            if text:
                yield "delta", text
        text = splitter.finish()
        if text:
            yield "delta", text
        yield "done", splitter.reply()

import json
import logging
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Tuple, Union

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from src.infra.llm.prompt import instructions, stream_instructions
from src.infra.llm.provider import build_chat_model
from src.infra.llm.scenarios import GENERAL, hint_level, scenario_rules
from src.infra.llm.subjects import subject_rules
from src.infra.llm.stream_split import MetaSplitter
from src.models.bot_reply import BotReply, parser
from src.models.session import Message

logger = logging.getLogger(__name__)

# How much of the conversation goes with each question: the last 10 questions
# and answers. The saved conversation stays whole.
MAX_HISTORY_MESSAGES = 20


@dataclass
class TutorAnswer:
    reply: BotReply
    # False when the model broke the reply schema and the reply was salvaged.
    parsed: bool
    input_tokens: int
    output_tokens: int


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

    @staticmethod
    def topic_line(topic: str) -> str:
        return topic.strip() or "nenhum ainda"

    @classmethod
    def prompt_values(
        cls,
        message: Message,
        session_messages: List[Message],
        topic: str,
        scenario: str,
        scenario_history: List[Message],
        subject: Optional[str] = None,
    ) -> dict:
        return {
            "user_question": message.content,
            "history": cls.parse_history(session_messages[-MAX_HISTORY_MESSAGES:]),
            "topic": cls.topic_line(topic),
            "scenario": scenario_rules(scenario, hint_level(scenario_history)),
            "subject": subject_rules(subject),
        }

    def chat_with_model(
        self,
        message: Message,
        session_messages: List[Message],
        topic: str = "",
        scenario: str = GENERAL,
        scenario_history: Optional[List[Message]] = None,
        subject: Optional[str] = None,
    ) -> BotReply:
        return self.ask(message, session_messages, topic, scenario, scenario_history, subject).reply

    def ask(
        self,
        message: Message,
        session_messages: List[Message],
        topic: str = "",
        scenario: str = GENERAL,
        scenario_history: Optional[List[Message]] = None,
        subject: Optional[str] = None,
    ) -> TutorAnswer:
        """The reply plus what the benchmark measures: schema kept or not, and token use.

        scenario_history is the part of the conversation since the scenario began;
        it sets the hint level. It defaults to the whole history."""
        prompt = PromptTemplate(
            template=instructions,
            input_variables=["user_question", "history", "topic", "scenario", "subject"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        output = (prompt | self.chat).invoke(
            self.prompt_values(
                message, session_messages, topic, scenario,
                session_messages if scenario_history is None else scenario_history,
                subject,
            )
        )
        usage = getattr(output, "usage_metadata", None) or {}
        # .text and not .content: Gemini answers with a list of blocks, not a string.
        raw = str(output.text)
        try:
            reply, parsed = parser.parse(raw), True
        except OutputParserException as error:
            logger.warning("Model reply did not match the schema: %s", error)
            reply, parsed = self.reply_from_raw(raw), False
        return TutorAnswer(
            reply=reply,
            parsed=parsed,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )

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
        # JSON cut at the output limit is not something to show a student.
        if text.startswith("{"):
            text = ""
        return BotReply(answer=text or "Não consegui gerar uma resposta agora. Tente de novo.", tooltip=[])

    async def stream_with_model(
        self,
        message: Message,
        session_messages: List[Message],
        topic: str = "",
        scenario: str = GENERAL,
        scenario_history: Optional[List[Message]] = None,
        subject: Optional[str] = None,
    ) -> AsyncIterator[Tuple[str, Union[str, BotReply]]]:
        """Yields ("delta", text) while the model writes, then ("done", BotReply)."""
        prompt = PromptTemplate(
            template=stream_instructions, input_variables=["user_question", "history", "topic", "scenario", "subject"]
        )
        chain = prompt | self.stream_chat
        splitter = MetaSplitter()
        async for chunk in chain.astream(
            self.prompt_values(
                message, session_messages, topic, scenario,
                session_messages if scenario_history is None else scenario_history,
                subject,
            )
        ):
            text = splitter.feed(str(chunk.text))
            if text:
                yield "delta", text
        text = splitter.finish()
        if text:
            yield "delta", text
        yield "done", splitter.reply()

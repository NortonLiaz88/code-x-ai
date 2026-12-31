import json
import logging
import re
import threading
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Tuple, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.utils.json import parse_json_markdown
from pydantic import ValidationError

from src.infra.llm.prompt import instructions, stream_instructions
from src.infra.llm.provider import build_chat_model
from src.infra.llm.scenarios import GENERAL, hint_level, scenario_rules
from src.infra.llm.subjects import subject_rules
from src.infra.llm.stream_split import MetaSplitter
from src.models.bot_reply import NO_ANSWER, BotReply, parser
from src.models.session import Message

logger = logging.getLogger(__name__)

# How much of the conversation goes with each question: the last 10 questions
# and answers, and the message that began the scenario when it is older. The
# saved conversation stays whole.
MAX_HISTORY_MESSAGES = 20

# Where each client says why the model stopped, and the reasons that mean the
# answer isn't whole: the output limit, the context limit, or a refusal midway.
_STOP_FIELDS = ("finish_reason", "stop_reason", "done_reason")
_CUT_REASONS = {"length", "max_tokens", "model_context_window_exceeded", "refusal"}
_END_REASONS = {"stop", "end_turn"}

# The reply's JSON comes alone or in a code fence.
_JSON_START = re.compile(r"^\s*(?=\{)|```(?:json)?\s*(?=\{)")
_LOOKS_LIKE_JSON = re.compile(r'^\s*(?:```(?:json)?\s*)?\{|\{\s*"answer"')


def was_cut(message: BaseMessage) -> bool:
    """Whether the provider says it stopped before the end of the answer."""
    return any(str(message.response_metadata.get(name)).lower() in _CUT_REASONS for name in _STOP_FIELDS)


def finished(message: BaseMessage) -> bool:
    """Whether the provider says the model ended its answer by itself."""
    return any(str(message.response_metadata.get(name)).lower() in _END_REASONS for name in _STOP_FIELDS)


def repaired_json(text: str) -> Optional[dict]:
    """For an answer that ended: small models sometimes forget the last brace."""
    try:
        data = parse_json_markdown(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def whole_json(text: str) -> Optional[dict]:
    """The JSON object in the text, or None when there is none or it doesn't end.

    LangChain's parser closes cut JSON by itself, so half an answer would look whole."""
    start = _JSON_START.search(text)
    if start is None:
        return None
    try:
        # strict=False: small models write line breaks inside the strings.
        return json.JSONDecoder(strict=False).raw_decode(text, start.end())[0]
    except ValueError:
        return None


@dataclass
class TutorAnswer:
    reply: BotReply
    # False when the answer was cut, or broke the reply schema and was salvaged.
    parsed: bool
    input_tokens: int
    output_tokens: int


class TutorModel:
    """Sends a student's question and the session history to the configured model."""

    def __init__(self, chat: Optional[BaseChatModel] = None, stream_chat: Optional[BaseChatModel] = None):
        # Built on first use so importing the app never needs a running model.
        self._chat = chat
        self._stream_chat = stream_chat
        # Questions run in threads: the first ones share the model one of them builds.
        self._building = threading.Lock()

    @property
    def chat(self) -> BaseChatModel:
        with self._building:
            if self._chat is None:
                self._chat = build_chat_model()
            return self._chat

    @property
    def stream_chat(self) -> BaseChatModel:
        # Streaming writes plain Markdown first, so it cannot run in JSON mode.
        with self._building:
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
    def recent_messages(session_messages: List[Message], scenario: str, scenario_history: List[Message]) -> List[Message]:
        """What the model reads. The scenario's first message has the student's
        code or exercise, which the last steps of the hint ladder need."""
        recent = session_messages[-MAX_HISTORY_MESSAGES:]
        if scenario != GENERAL and len(scenario_history) > len(recent):
            return [scenario_history[0], *recent]
        return recent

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
            "history": cls.parse_history(cls.recent_messages(session_messages, scenario, scenario_history)),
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
        if was_cut(output):
            logger.warning("Model reply was cut before its end")
            reply, parsed = BotReply(answer=NO_ANSWER), False
        else:
            try:
                data = whole_json(raw) or (repaired_json(raw) if finished(output) else None)
                reply, parsed = BotReply.model_validate(data), True
            except ValidationError as error:
                logger.warning("Model reply did not match the schema: %s", error)
                reply, parsed = self.reply_from_raw(raw), False
        return TutorAnswer(
            reply=reply,
            parsed=parsed,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )

    @staticmethod
    def reply_from_raw(raw: str) -> BotReply:
        """Salvage a reply outside the schema: use its JSON if it has an answer, else the plain text."""
        text = raw.strip()
        data = whole_json(text) or {}
        if isinstance(data.get("answer"), str):
            tooltip = data.get("tooltip")
            topic = data.get("topic")
            return BotReply(
                answer=data["answer"],
                tooltip=tooltip if isinstance(tooltip, list) else [],
                topic=topic if isinstance(topic, str) else "",
            )
        # Half a JSON, or one without an answer, is not something to show a student.
        if _LOOKS_LIKE_JSON.search(text):
            text = ""
        return BotReply(answer=text or NO_ANSWER, tooltip=[])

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
        cut = False
        async for chunk in chain.astream(
            self.prompt_values(
                message, session_messages, topic, scenario,
                session_messages if scenario_history is None else scenario_history,
                subject,
            )
        ):
            cut = cut or was_cut(chunk)
            text = splitter.feed(str(chunk.text))
            if text:
                yield "delta", text
        # Cut after the marker, the answer is whole and only quick replies are lost.
        if cut and splitter.meta is None:
            logger.warning("Streamed reply was cut before its end")
            yield "done", BotReply(answer=NO_ANSWER)
            return
        text = splitter.finish()
        if text:
            yield "delta", text
        yield "done", splitter.reply()

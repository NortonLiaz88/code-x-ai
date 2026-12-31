"""Builds the chat model the tutor talks to, from environment variables.

LLM_PROVIDER picks the backend:
- ``ollama`` (default): a local model served by Ollama at OLLAMA_URL.
- ``groq``: Groq's hosted API, authenticated with API_KEY.
- ``anthropic``: Claude's API, authenticated with ANTHROPIC_API_KEY.
- ``gemini``: Google's Gemini API, authenticated with GEMINI_API_KEY.

LLM_MODEL names the model for any provider. Switching providers is an
environment change only; the rest of the tutor does not know which one runs.
Each hosted provider has its own key variable, so the benchmark can ask all of
them in the same run.
"""

import os

from langchain_core.language_models.chat_models import BaseChatModel

from src.models.bot_reply import BotReply

DEFAULT_PROVIDER = "ollama"
DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "groq": "llama-3.3-70b-versatile",
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-3.8-flash",
}
# The variable that holds each hosted provider's key, and what to call that key.
API_KEYS = {
    "groq": ("API_KEY", "a Groq API key"),
    "anthropic": ("ANTHROPIC_API_KEY", "a Claude API key"),
    "gemini": ("GEMINI_API_KEY", "a Gemini API key"),
}
DEFAULT_OLLAMA_URL = "http://localhost:11434"
TEMPERATURE = 0.2

# Limits for every provider, so one question can't run up the bill or hang.
# A reply has at most 80 words and 8 lines of code; the rest is room for the
# JSON around it and for Gemini's thinking, which is paid as output too.
MAX_OUTPUT_TOKENS = 2048
# The API gives up on the tutor after 120 s (TUTOR_TIMEOUT_MS): two tries fit in it.
TIMEOUT_SECONDS = 50
MAX_TRIES = 2


def provider_name() -> str:
    return os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()


def model_name(provider: str) -> str:
    # GROQ_MODEL is the name used before LLM_MODEL existed; keep honouring it.
    legacy = os.getenv("GROQ_MODEL") if provider == "groq" else None
    return os.getenv("LLM_MODEL") or legacy or DEFAULT_MODELS[provider]


def model_info() -> dict:
    """Which provider and model answered, so the API can compare them."""
    provider = provider_name()
    return {"provider": provider, "model": model_name(provider) if provider in DEFAULT_MODELS else ""}


def api_key(provider: str) -> str:
    variable, description = API_KEYS[provider]
    key = os.getenv(variable)
    if not key:
        raise ValueError(f"LLM_PROVIDER={provider} needs {variable} ({description}).")
    return key


def build_chat_model(json_mode: bool = True) -> BaseChatModel:
    """json_mode=False is for streaming, where the answer comes first as plain text."""
    provider = provider_name()
    return build_chat_model_for(provider, model_name(provider) if provider in DEFAULT_MODELS else "", json_mode)


def build_chat_model_for(provider: str, model: str, json_mode: bool = True) -> BaseChatModel:
    """Any provider and model, as the benchmark compares them; the rest still comes from env."""
    if provider not in DEFAULT_MODELS:
        supported = ", ".join(sorted(DEFAULT_MODELS))
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use one of: {supported}.")

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
            temperature=TEMPERATURE,
            num_predict=MAX_OUTPUT_TOKENS,
            # Its client never tries again, and a local model may have to load first.
            client_kwargs={"timeout": TIMEOUT_SECONDS * MAX_TRIES},
            # Ask Ollama for JSON so small local models keep to the reply schema.
            format="json" if json_mode else None,
        )

    if provider == "anthropic":
        return _claude(model, json_mode)
    if provider == "gemini":
        return _gemini(model, json_mode)

    from langchain_groq import ChatGroq

    # No JSON mode: only the prompt asks for the format, and the benchmark counts
    # the replies that miss it.
    return ChatGroq(
        model=model,
        api_key=api_key(provider),
        temperature=TEMPERATURE,
        max_tokens=MAX_OUTPUT_TOKENS,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_TRIES - 1,
    )


def _claude(model: str, json_mode: bool) -> BaseChatModel:
    key = api_key("anthropic")
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=model,
        api_key=key,
        # No temperature: Claude Haiku 5.5 doesn't take one.
        max_tokens=MAX_OUTPUT_TOKENS,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_TRIES - 1,
        # On by default: it would delay the first word and use up max_tokens.
        thinking={"type": "disabled"},
        output_config={"format": _claude_reply_format()} if json_mode else None,
    )


def _claude_reply_format() -> dict:
    """Claude has no plain JSON mode: it is given the schema of the reply."""
    from anthropic import transform_schema

    schema = transform_schema(BotReply)
    # An empty list or topic is a choice the model makes, not a field it forgot.
    return {"type": "json_schema", "schema": {**schema, "required": list(schema["properties"])}}


def _gemini(model: str, json_mode: bool) -> BaseChatModel:
    key = api_key("gemini")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        api_key=key,
        # No temperature: Gemini Flash dropped it from 3.6 on.
        max_output_tokens=MAX_OUTPUT_TOKENS,
        timeout=TIMEOUT_SECONDS,
        # This client counts the first try too.
        max_retries=MAX_TRIES,
        # Gemini 3 thinks before it answers; low is for short, quick replies.
        thinking_level="low",
        response_mime_type="application/json" if json_mode else None,
    )

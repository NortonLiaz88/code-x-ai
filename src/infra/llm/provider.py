"""Builds the chat model the tutor talks to, from environment variables.

LLM_PROVIDER picks the backend:
- ``ollama`` (default): a local model served by Ollama at OLLAMA_URL.
- ``groq``: Groq's hosted API, authenticated with API_KEY.

LLM_MODEL names the model for either provider. Switching providers is an
environment change only; the rest of the tutor does not know which one runs.
"""

import os

from langchain_core.language_models.chat_models import BaseChatModel

DEFAULT_PROVIDER = "ollama"
DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "groq": "llama-3.3-70b-versatile",
}
DEFAULT_OLLAMA_URL = "http://localhost:11434"
TEMPERATURE = 0.2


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
            # Ask Ollama for JSON so small local models keep to the reply schema.
            format="json" if json_mode else None,
        )

    from langchain_groq import ChatGroq

    api_key = os.getenv("API_KEY")
    if not api_key:
        raise ValueError("LLM_PROVIDER=groq needs API_KEY (a Groq API key).")
    return ChatGroq(model=model, api_key=api_key, temperature=TEMPERATURE)

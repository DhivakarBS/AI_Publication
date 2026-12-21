"""Provider-agnostic LLM client with strict Pydantic structured outputs."""

from __future__ import annotations

import os
from typing import Any, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
SUPPORTED_PROVIDERS = ("gemini", "groq", "ollama")


def get_llm(provider: str | None = None, temperature: float = 0.1) -> Any:
    """Instantiate a chat model for the configured provider using lazy imports."""
    selected = (provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()

    if selected == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    if selected == "groq":
        from langchain_groq import ChatGroq

        model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return ChatGroq(model=model, temperature=temperature)

    if selected == "ollama":
        from langchain_ollama import ChatOllama

        model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        return ChatOllama(model=model, temperature=temperature)

    raise ValueError(
        f"Unsupported LLM provider: {selected!r}. "
        f"Expected one of: {', '.join(SUPPORTED_PROVIDERS)}."
    )


def invoke_structured(
    system_prompt: str,
    user_prompt: str,
    schema: Type[T],
    provider: str | None = None,
) -> T:
    """Invoke the configured LLM and return a validated instance of ``schema``."""
    llm = get_llm(provider=provider)
    structured_llm = llm.with_structured_output(schema)
    result = structured_llm.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )
    if isinstance(result, schema):
        return result
    if isinstance(result, dict):
        return schema.model_validate(result)
    return schema.model_validate(result, from_attributes=True)

"""Provider-agnostic LLM client with strict Pydantic structured outputs and 429 retry backoff."""

from __future__ import annotations

import os
from pathlib import Path
import random
import re
import time
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

T = TypeVar("T", bound=BaseModel)

DEFAULT_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
SUPPORTED_PROVIDERS = ("gemini", "groq", "ollama")

_RETRY_DELAY_PATTERNS = (
    re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
    re.compile(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for HTTP 429 / RESOURCE_EXHAUSTED / transient rate-limit exceptions."""
    cls_name = type(exc).__name__.lower()
    if "ratelimit" in cls_name or "resourceexhausted" in cls_name:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "resource_exhausted",
            "rate limit",
            "rate_limit",
            "too many requests",
            "quota exceeded",
        )
    )


def _is_transient_server_error(exc: Exception) -> bool:
    """Return True for transient 5xx / overload / deadline errors worth retrying."""
    cls_name = type(exc).__name__.lower()
    if "serviceunavailable" in cls_name or "deadlineexceeded" in cls_name or "internalservererror" in cls_name:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "unavailable",
            "500",
            "deadline_exceeded",
            "overloaded",
            "high demand",
        )
    )


def _extract_raw_retry_delay(exc: Exception) -> float | None:
    """Extract raw retry delay in seconds from an exception message, if present."""
    msg = str(exc)
    for pattern in _RETRY_DELAY_PATTERNS:
        match = pattern.search(msg)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
    return None


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True for daily quota exhaustion errors that should fail fast without retrying."""
    msg = str(exc).lower()
    if "requestsperday" in msg or "perday" in msg:
        return True
    raw_delay = _extract_raw_retry_delay(exc)
    if raw_delay is not None and raw_delay > 120.0:
        return True
    return False


def _parse_retry_delay(
    exc: Exception,
    attempt: int,
    base_delay: float = 5.0,
    max_delay: float = 60.0,
) -> float:
    """Parse provider ``retryDelay`` when present; otherwise use capped exponential backoff + jitter."""
    raw_delay = _extract_raw_retry_delay(exc)
    if raw_delay is not None:
        return min(max_delay, max(0.5, raw_delay))
    exp = min(max_delay, base_delay * (2 ** max(0, attempt - 1)))
    jitter = random.uniform(0.0, min(2.0, exp * 0.1))
    return min(max_delay, exp + jitter)


def get_llm(provider: str | None = None, temperature: float = 0.1) -> Any:
    """Instantiate a chat model for the configured provider using lazy imports."""
    selected = (provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()

    if selected == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("RI_GEMINI_MODEL") or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            timeout=60,
            max_retries=0,
        )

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
    max_retries: int = 3,
) -> T:
    """Invoke the configured LLM with retry backoff on 429 rate limits and validate ``schema``."""
    llm = get_llm(provider=provider)
    structured_llm = llm.with_structured_output(schema)
    messages = [
        ("system", system_prompt),
        ("human", user_prompt),
    ]

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            result = structured_llm.invoke(messages)
            break
        except Exception as exc:
            if _is_daily_quota_error(exc):
                raise
            is_rate = _is_rate_limit_error(exc)
            is_server = _is_transient_server_error(exc)
            if (not is_rate and not is_server) or attempt >= max_retries:
                raise
            last_error = exc
            if is_rate:
                delay = _parse_retry_delay(exc, attempt, base_delay=5.0, max_delay=60.0)
                label = "429 rate limit"
            else:
                delay = _parse_retry_delay(exc, attempt, base_delay=3.0, max_delay=30.0)
                label = "transient server error"
            print(
                f"[retry] {label} hit; waiting {delay:.1f}s "
                f"before attempt {attempt + 1}/{max_retries}..."
            )
            time.sleep(delay)
    else:
        if last_error is not None:
            raise last_error
        raise RuntimeError("Structured LLM invocation failed unexpectedly.")

    if isinstance(result, schema):
        return result
    if isinstance(result, dict):
        return schema.model_validate(result)
    return schema.model_validate(result, from_attributes=True)

"""LLM access. One entry point for structured output with retries and an optional fallback model."""
from __future__ import annotations

import json
import os
from typing import Type, TypeVar

from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)
_override = None


def set_llm(llm) -> None:
    """Inject a model (tests / custom providers)."""
    global _override
    _override = llm


def _normalize_model_spec(spec: str) -> str:
    s = (spec or "").strip()
    if not s or ":" in s:
        return s
    low = s.lower()
    if low.startswith("gemini") and (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        return f"google_genai:{s}"
    if low.startswith("claude"):
        return f"anthropic:{s}"
    if low.startswith(("gpt-", "o1", "o3", "o4")):
        return f"openai:{s}"
    return s


def _build(spec: str):
    from langchain.chat_models import init_chat_model
    return init_chat_model(_normalize_model_spec(spec))


def get_llm():
    if _override is not None:
        return _override
    if config.OFFLINE:
        from .offline import OfflineLLM
        return OfflineLLM()
    return _build(config.MODEL)


def _fallback_llm():
    if _override is not None or config.OFFLINE or not config.FALLBACK_MODEL:
        return None
    return _build(config.FALLBACK_MODEL)


def _with_validation(llm, schema: Type[T]) -> Runnable:
    def coerce(x):
        if isinstance(x, schema):
            return x
        if isinstance(x, dict):
            return schema.model_validate(x)
        raise ValueError(f"model returned no parsable {schema.__name__}")
    return llm.with_structured_output(schema) | RunnableLambda(coerce)


def structured_call(schema: Type[T], system: str, instructions: str, context: dict) -> T:
    """Call the model for a Pydantic-typed answer.
    Reliability stack: schema-bound output -> validation -> 3 retries w/ backoff -> fallback model."""
    messages = [("system", system),
                ("human", f"{instructions}\n\n<context>\n{json.dumps(context, default=str)}\n</context>")]
    chain = _with_validation(get_llm(), schema).with_retry(
        stop_after_attempt=3, wait_exponential_jitter=True, exponential_jitter_params={"multiplier": 0.5})
    fb = _fallback_llm()
    if fb is not None:
        chain = chain.with_fallbacks([_with_validation(fb, schema).with_retry(stop_after_attempt=2)])
    return chain.invoke(messages)


def tool_calling_model(tools: list):
    return get_llm().bind_tools(tools)

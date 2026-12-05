"""
Helpers shared by the numbered examples.

The examples run without an LLM: they use a :class:`~spade_llm.ScriptedProvider`
with the answers an LLM would give. To use a real model, set ``SPADE_LLM_MODEL``
to a LiteLLM model name (and the API key it needs), e.g.::

    SPADE_LLM_MODEL=openai/gpt-4o-mini OPENAI_API_KEY=... python examples/02_tools.py
    SPADE_LLM_MODEL=ollama/llama3.2 python examples/02_tools.py
"""

import os
from typing import Any, Iterable

from spade_llm import ScriptedProvider
from spade_llm.providers import BaseLLMProvider, LLMProvider


def make_provider(script: Iterable[Any] = (), default: Any = "OK", stream_delay: float = 0.0) -> BaseLLMProvider:
    """A real LLM if ``SPADE_LLM_MODEL`` is set; otherwise one that answers ``script``."""
    model = os.environ.get("SPADE_LLM_MODEL")
    if model:
        return LLMProvider(model=model)
    return ScriptedProvider(script, default=default, stream_delay=stream_delay)


def quiet(body: str, sender: str) -> None:
    """A ``display_callback`` for ChatAgent that shows nothing (the examples print the answers)."""

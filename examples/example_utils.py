"""
Helpers shared by the numbered examples.

The examples run without an LLM: they use a :class:`~spade_llm.ScriptedProvider`
with the answers an LLM would give. To use a real model, give a LiteLLM model name
(and the API key it needs) with ``--model``, or in ``SPADE_LLM_MODEL``::

    OPENAI_API_KEY=... python examples/02_tools.py --model openai/gpt-4o-mini
    python examples/02_tools.py --model ollama/llama3.2
    SPADE_LLM_MODEL=openai/gpt-4o-mini python examples/02_tools.py
"""

import argparse
import os
import sys
from typing import Any, Iterable, Optional

from spade_llm import ScriptedProvider
from spade_llm.providers import BaseLLMProvider, LLMProvider

MODEL_HELP = (
    "LiteLLM model name of a real LLM, e.g. openai/gpt-4o-mini or ollama/llama3.2 "
    "(default: SPADE_LLM_MODEL, or scripted answers without an LLM)"
)


def add_model_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--model`` to the arguments of an example."""
    parser.add_argument("--model", default=os.environ.get("SPADE_LLM_MODEL"), help=MODEL_HELP)


def choose_llm() -> None:
    """Read ``--model`` from the command line and say which LLM the example uses."""
    main_module = sys.modules["__main__"]
    parser = argparse.ArgumentParser(
        description=main_module.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_model_argument(parser)
    use_model(parser.parse_args().model)


def use_model(model: Optional[str], announce: bool = True) -> None:
    """Use a real LLM (a LiteLLM model name) or, with ``None``, the scripted answers."""
    if model:
        os.environ["SPADE_LLM_MODEL"] = model  # also for the processes the example starts
    else:
        os.environ.pop("SPADE_LLM_MODEL", None)
    if announce:
        if model:
            print(f"LLM: {model}\n")
        else:
            print("LLM: scripted answers (use --model to try a real LLM, e.g. --model openai/gpt-4o-mini)\n")


def make_provider(script: Iterable[Any] = (), default: Any = "OK", stream_delay: float = 0.0) -> BaseLLMProvider:
    """
    The LLM of an agent: the model chosen with ``--model`` (or ``SPADE_LLM_MODEL``);
    without one, a :class:`~spade_llm.ScriptedProvider` that answers ``script``.
    """
    model = os.environ.get("SPADE_LLM_MODEL")
    if model:
        import litellm

        litellm.suppress_debug_info = True  # no "Give Feedback / Get Help" lines in the output
        return LLMProvider(model=model)
    return ScriptedProvider(script, default=default, stream_delay=stream_delay)


def quiet(body: str, sender: str) -> None:
    """A ``display_callback`` for ChatAgent that shows nothing (the examples print the answers)."""

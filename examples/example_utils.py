"""
Helpers shared by the numbered examples.

The examples run without an LLM: they use a :class:`~spade_llm.ScriptedProvider`
with the answers an LLM would give. To use a real model, give a LiteLLM model name
(and the API key it needs) with ``--model``, or in ``SPADE_LLM_MODEL``::

    OPENAI_API_KEY=... python examples/02_tools.py --model openai/gpt-4o-mini
    python examples/02_tools.py --model ollama/llama3.2
    SPADE_LLM_MODEL=openai/gpt-4o-mini python examples/02_tools.py

``--base-url`` (or ``SPADE_LLM_BASE_URL``) is the URL of the API, for servers
that are not the default one of the provider: Ollama or vLLM in another
machine, an OpenAI-compatible proxy...::

    python examples/02_tools.py --model ollama/llama3.2 --base-url http://gpu-server:11434
    python examples/02_tools.py --model openai/my-model --base-url http://localhost:8000/v1
"""

import argparse
import inspect
import os
import sys
from typing import Any, Iterable, Optional

import spade

from spade_llm import ScriptedProvider
from spade_llm.providers import BaseLLMProvider, LLMProvider

MODEL_HELP = (
    "LiteLLM model name of a real LLM, e.g. openai/gpt-4o-mini or ollama/llama3.2 "
    "(default: SPADE_LLM_MODEL, or scripted answers without an LLM)"
)


def add_model_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--model`` and ``--base-url`` to the arguments of an example."""
    parser.add_argument("--model", default=os.environ.get("SPADE_LLM_MODEL"), help=MODEL_HELP)
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SPADE_LLM_BASE_URL"),
        help="URL of the API of the model, e.g. http://localhost:11434 (default: SPADE_LLM_BASE_URL, "
        "or the URL of the provider)",
    )


def choose_llm() -> None:
    """Read ``--model`` from the command line and say which LLM the example uses."""
    main_module = sys.modules["__main__"]
    parser = argparse.ArgumentParser(
        description=main_module.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_model_argument(parser)
    args = parser.parse_args()
    use_model(args.model, args.base_url)


def use_model(model: Optional[str], base_url: Optional[str] = None, announce: bool = True) -> None:
    """Use a real LLM (a LiteLLM model name, at ``base_url``) or, with ``None``, the scripted answers."""
    # In the environment, also for the processes the example starts
    for name, value in (("SPADE_LLM_MODEL", model), ("SPADE_LLM_BASE_URL", base_url)):
        if value:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)
    if announce:
        if model:
            print(f"LLM: {model}" + (f" at {base_url}" if base_url else "") + "\n")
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
        return LLMProvider(model=model, base_url=os.environ.get("SPADE_LLM_BASE_URL"))
    return ScriptedProvider(script, default=default, stream_delay=stream_delay)


def quiet(body: str, sender: str) -> None:
    """A ``display_callback`` for ChatAgent that shows nothing (the examples print the answers)."""


async def start_together(*agents: Any) -> None:
    """
    Start the agents together, at a barrier: none of them begins (or talks to another
    one) until all of them have started, so no message goes to an agent that does not
    exist yet. It needs SPADE 4.3; with older versions, the agents start in order.
    """
    if "barrier" in inspect.signature(spade.start_agents).parameters:
        await spade.start_agents(list(agents), barrier=True)
    else:  # SPADE 4.2
        for agent in agents:
            await agent.start()

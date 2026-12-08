"""Command line options of the showcases, the same as those of the numbered examples.

    --model      LiteLLM model name, e.g. openai/gpt-4o-mini or ollama/llama3.2
                 (default: SPADE_LLM_MODEL)
    --base-url   URL of the API of the model, e.g. http://localhost:11434
                 (default: SPADE_LLM_BASE_URL, or the URL of the provider)

and, in the RAG showcases::

    --embedding-model  LiteLLM name of the embedding model, e.g. ollama/nomic-embed-text
                       (default: SPADE_LLM_EMBEDDING_MODEL)

Unlike the numbered examples, the showcases need a real LLM. A ``.env`` file
(see ``.env.example``) is read first, so it can hold these defaults and the API
keys. The agents use an embedded XMPP server, as in the examples.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Optional

from spade_llm.providers import LLMProvider
from spade_llm.utils import load_env_vars

ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"  # .env of the project
MODEL_EXAMPLE = "--model ollama/llama3.2 --base-url http://localhost:11434"


def parse_args(
    configure: Optional[Callable[[argparse.ArgumentParser], None]] = None,
    needs_model: bool = True,
    embeddings: bool = False,
) -> argparse.Namespace:
    """Read the options of the showcase (``configure`` adds its own options).

    The showcase ends with a message if it needs a model and none is given.
    """
    if Path(".env").exists() or ROOT_ENV.exists():
        load_env_vars()
    main_module = sys.modules["__main__"]
    parser = argparse.ArgumentParser(
        description=main_module.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("SPADE_LLM_MODEL"),
        help="LiteLLM model name, e.g. openai/gpt-4o-mini or ollama/llama3.2 (default: SPADE_LLM_MODEL)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SPADE_LLM_BASE_URL"),
        help="URL of the API of the model, e.g. http://localhost:11434 "
        "(default: SPADE_LLM_BASE_URL, or the URL of the provider)",
    )
    if embeddings:
        parser.add_argument(
            "--embedding-model",
            default=os.environ.get("SPADE_LLM_EMBEDDING_MODEL"),
            help="LiteLLM name of the embedding model, e.g. ollama/nomic-embed-text or "
            "openai/text-embedding-3-small (default: SPADE_LLM_EMBEDDING_MODEL)",
        )
    if configure:
        configure(parser)
    args = parser.parse_args()
    if needs_model and not args.model:
        parser.error(f"this showcase needs a real LLM: give it with --model (or SPADE_LLM_MODEL), e.g. {MODEL_EXAMPLE}")
    if embeddings and not args.embedding_model:
        parser.error(
            "this showcase needs an embedding model: give it with --embedding-model (or SPADE_LLM_EMBEDDING_MODEL), "
            "e.g. --embedding-model ollama/nomic-embed-text"
        )
    at = f" at {args.base_url}" if args.base_url else ""
    if args.model:
        print(f"LLM: {args.model}{at}")
    if embeddings:
        print(f"Embeddings: {args.embedding_model}{at}")
    print()

    import litellm

    litellm.suppress_debug_info = True
    return args


def make_provider(args: argparse.Namespace, **kwargs) -> LLMProvider:
    """The provider of the model given with --model and --base-url."""
    return LLMProvider(model=args.model, base_url=args.base_url, **kwargs)


def make_embedding_provider(args: argparse.Namespace, **kwargs) -> LLMProvider:
    """The provider of the embedding model given with --embedding-model and --base-url."""
    return LLMProvider(model=args.embedding_model, base_url=args.base_url, **kwargs)

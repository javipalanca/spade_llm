"""Launcher of the showcases.

List the showcases and choose one::

    python examples/showcases/run.py

Run one by name or number, with its options (the same as the examples)::

    python examples/showcases/run.py guardrails --model openai/gpt-4o-mini
    python examples/showcases/run.py 3 --model ollama/llama3.2 --base-url http://localhost:11434

Help of a showcase::

    python examples/showcases/run.py guardrails --help
"""

import ast
import shlex
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple, Optional

HERE = Path(__file__).resolve().parent


class Showcase(NamedTuple):
    name: str
    path: str  # relative to this directory
    needs: str = ""  # what it needs besides spade_llm and an LLM

    @property
    def title(self) -> str:
        """The first line of the docstring of the showcase."""
        tree = ast.parse((HERE / self.path).read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree) or ""
        return doc.strip().splitlines()[0] if doc.strip() else self.name


SHOWCASES = [
    Showcase("multi_provider_chat", "multi_provider_chat.py"),
    Showcase("spanish_to_english_translator", "spanish_to_english_translator.py"),
    Showcase("ollama_with_tools", "ollama_with_tools.py", "a model with tools"),
    Showcase("guardrails", "guardrails.py"),
    Showcase("langchain_tools", "langchain_tools.py", "spade_llm[langchain] ddgs wikipedia"),
    Showcase("simple_coordinator", "simple_coordinator.py"),
    Showcase("document_workflow", "document_workflow.py", "spade_llm[langchain] wikipedia"),
    Showcase(
        "coordinator_params_predict",
        "coordinator_params_predict/coordinator_predict.py",
        "joblib pandas scikit-learn",
    ),
    Showcase(
        "rag_system_ollama_chroma",
        "rag_system_ollama_chroma.py",
        "spade_llm[chroma], --embedding-model (no chat LLM)",
    ),
    Showcase("rag_vs_no_rag", "rag_vs_no_rag.py", "spade_llm[chroma], --embedding-model"),
    Showcase("valencia_smartCity_mcp", "valencia_smartCity_mcp.py", "uv"),
    Showcase("trip_planner", "trip_planner.py", "uv, Node.js (npx)"),
    Showcase(
        "github_issues_monitor_complex",
        "github_issues_monitor_complex.py",
        "MCP URLs of composio.dev; an XMPP server with WebSocket for the expert",
    ),
]


def find(key: str) -> Optional[Showcase]:
    """The showcase with this number or name (or the only one whose name starts with it)."""
    if key.isdigit() and 1 <= int(key) <= len(SHOWCASES):
        return SHOWCASES[int(key) - 1]
    matches = [s for s in SHOWCASES if s.name == key] or [s for s in SHOWCASES if s.name.startswith(key)]
    return matches[0] if len(matches) == 1 else None


def print_list() -> None:
    print("Showcases (they need a real LLM: --model, and --base-url for a local server):\n")
    for number, showcase in enumerate(SHOWCASES, 1):
        print(f"  {number:2}. {showcase.name:31} {showcase.title}")
        if showcase.needs:
            print(f"      {'':31} needs: {showcase.needs}")
    print("\nRun one:  python examples/showcases/run.py <number or name> --model <model> [--base-url <url>]")


def choose() -> Optional[tuple[Showcase, list[str]]]:
    """Ask for a showcase and its options."""
    while True:
        key = input("\nShowcase (number or name, empty to quit): ").strip()
        if not key:
            return None
        showcase = find(key)
        if showcase:
            break
        print(f"There is no showcase {key!r}")
    options = input("Options (e.g. --model ollama/llama3.2 --base-url http://localhost:11434): ")
    return showcase, shlex.split(options)


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-l", "--list"):
        print_list()
        chosen = choose() if len(sys.argv) < 2 and sys.stdin.isatty() else None
        if chosen is None:
            return 0
        showcase, options = chosen
    elif sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    else:
        showcase = find(sys.argv[1])
        if showcase is None:
            print(f"There is no showcase {sys.argv[1]!r}\n")
            print_list()
            return 2
        options = sys.argv[2:]

    print(f"\n> {showcase.name}: {showcase.title}\n")
    try:
        return subprocess.call([sys.executable, str(HERE / showcase.path), *options])
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

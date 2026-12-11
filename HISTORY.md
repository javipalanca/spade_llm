# History

The most important changes of each version. All the details are in the
[changelog](CHANGELOG.md).

## [0.5.0] - 2026-12-11

- **LLM inspector** in the web interface of SPADE 4.3+: each conversation step by step (LLM
  calls, tool calls, guardrails, questions), tokens and cost, and the questions waiting for an
  answer, answered from the page. Built on the new `llm.*` events of `agent.events`.
- Links from each conversation of the inspector to its OpenTelemetry traces (`SPADE_TRACE_URL`).
- The multi-agent examples start their agents together, at a barrier (SPADE 4.3+).

## [0.4.0] - 2026-12-08

- **Multi-agent patterns**: agents as tools of an LLM (`AgentTool`), handoffs and swarms
  (`HandoffTool`), a rewritten `CoordinatorAgent`, and a directory of agents in XMPP PubSub.
- **Workflows**: fixed steps of agents, Python functions and people (`Sequential`, `Parallel`,
  `Loop`, `Route`), saved after each step and resumed after a restart; `WorkflowAgent`.
- **Protocols**: SPADE agents as an MCP server (`spade-llm mcp-serve`) and an A2A bridge with the
  official `a2a-sdk`.
- **Tools**: `@tool` builds the schema from type hints and docstrings and validates the arguments;
  `ToolContext`, parallel tool calls and persistent MCP sessions.
- **Control**: hooks around messages, LLM calls and tools; human-in-the-loop interrupts and tool
  approvals that survive a restart.
- **Production**: concurrent and durable conversations (SQLite, Redis), streaming, usage and cost,
  and OpenTelemetry traces across agents.
- **Testing**: `ScriptedProvider`, and 17 step-by-step examples that run without an LLM or a server.
- Requires SPADE 4.2 and supports Python 3.11 to 3.14. Many fixes: lost messages, conversations
  stuck after an error, Gemini tool calls, `ChatAgent` sessions and memory paths.

## [0.3.0] - 2026-03-31

- One `LLMProvider` backed by LiteLLM for all the models (replaces the provider classes).
- RAG: document loaders, text splitters, a Chroma vector store, retrievers, `RetrievalAgent` and
  `RetrievalTool`.
- Structured outputs with Pydantic models.
- Parallel subagents in the coordinator.
- Packaging with `pyproject.toml`, uv and ruff.

## [0.2.0] - 2025-10-02

- `CoordinatorAgent`, new examples, tests and documentation.

## [0.1.1] - 2025-08-10

- Documentation and examples.

## [0.1.0] - 2025-07-30

- First release.

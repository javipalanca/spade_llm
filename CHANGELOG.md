# Changelog

## [0.5.0] - 2026-12-11

### Added

- **LLM inspector** in the web interface of the agents (with SPADE 4.3 or later): the model, tools, guardrails, hooks and settings of each `LLMBehaviour`; each conversation step by step (messages, LLM calls with tokens, cost and time, tool calls with arguments and results, guardrails, interrupts, handoffs, answers); the context the LLM sees; the tokens and cost; and the questions waiting for an answer, which can be answered from the page. A card in the dashboard and a panel in the page of each `LLMBehaviour`. `LLMAgent` adds it by itself; an `LLMBehaviour` adds it when it starts. JSON API under `/spade/api/llm`.
- **`llm.*` events** in the event bus of the agent (`agent.events`): `llm.message`, `llm.guardrail`, `llm.model.request`, `llm.model.response`, `llm.model.error`, `llm.tool.call`, `llm.tool.result`, `llm.interrupt`, `llm.interrupt.answered`, `llm.handoff`, `llm.response` and `llm.conversation` (see `spade_llm.events`). `trace=False` in `LLMAgent` and `LLMBehaviour` turns them off. Nothing is published with an older SPADE.
- `LLMBehaviour.answer_interrupt(interrupt_id, answer)`: answer a pending interrupt on behalf of the person who was asked.
- The results of guardrails say which guardrail gave them (`metadata["guardrail"]`).
- Example `18_web_inspector.py`.
- The `llm.*` events carry the `trace_id` of their OpenTelemetry trace, and the inspector shows the traces of each conversation, as links with `SPADE_TRACE_URL` (or `trace_url` of the web interface). New `spade_llm.tracing.current_trace_id()`.
- The multi-agent examples start their agents together, at a barrier (`spade.start_agents(agents, barrier=True)`, SPADE 4.3), with `start_together()` of `examples/example_utils.py`: no agent talks to one that has not started yet. An `LLMAgent` at a barrier does not call its LLM until all the agents have started; the messages that arrive meanwhile are answered then.

## [0.4.0] - 2026-12-08

### Added

#### Multi-agent patterns

- **Agents as tools** (`AgentTool`): the LLM asks another agent and gets its answer as the result of the tool. Answers are received without polling (a `ReplyReceiver` behaviour and a `RequestTracker` match them by thread and sender), several agents can be asked at once, and the questions of one conversation to an agent share a thread so it keeps the context. `LLMAgent.ask_agent()` and `LLMBehaviour.ask_agent()` do the same from code. Late answers are recognised and dropped.
- **Handoffs and swarms** (`HandoffTool`, `Handoff`): an agent transfers the conversation, with its history and a note, to another agent, which answers the user from then on. The first agent ends the conversation with the new state `handed_off` and forwards later messages; `ChatAgent` follows the handoff. Agents that can transfer to each other form a swarm.
- **Directory of agents**: `LLMAgent(description=..., skills=..., directory=True)` publishes an `AgentCard` (description, skills, tools) in the PubSub service of the XMPP server and removes it when the agent stops. `find_agents(query, skill)`, `AgentDirectory`, and `discovery_tools()` (`find_agents` and `ask_agent` tools for the LLM). New dependency: `spade_pubsub>=0.4.0`.

#### Workflows

- **Workflows** (`spade_llm.workflows`): fixed steps with a shared state. `FunctionStep` (Python functions), `AgentStep` (agents asked by XMPP, with prompt templates of the state and one thread per run and agent), `HumanStep` (questions and approvals that pause the run), `Sequential`, `Parallel`, `Loop` (`until`, `max_iterations`) and `Route`. The progress is saved after each step (in a `ConversationStore`), so `Workflow.resume()` goes on after a question, an error or a restart without repeating the steps done. `WorkflowAgent` serves a workflow as an agent: each message is a run, the output is the answer, its questions go by XMPP (answered from a `ChatAgent` or the human expert web interface), and the runs saved before a restart are resumed.

#### Protocols: MCP server and A2A

- **Gateway agent** (`spade_llm.protocols.GatewayAgent`): a SPADE agent that asks other agents on behalf of clients outside XMPP; the requests of one client conversation to an agent share a thread, so the agent keeps the context.
- **SPADE agents as an MCP server**: `spade-llm mcp-serve` (stdio or Streamable HTTP) and `create_mcp_server()` make each agent a tool `ask_<agent>(message, conversation_id)` for Claude Desktop, IDEs and other MCP clients; `--directory` adds the tools `find_agents` and `ask_agent` for the agents of the directory. Works with mcp 1.x and 2.x.
- **A2A bridge** with the official `a2a-sdk` (new extra `spade_llm[a2a]`): `A2AServer` and `spade-llm a2a-serve` serve a SPADE agent as an A2A agent (card from its directory card, one A2A context per conversation); `A2AAgentTool` uses a remote A2A agent as a tool; `A2AProxyAgent` brings a remote A2A agent into XMPP, with its card in the directory; `RemoteA2AAgent` is a small A2A client.

#### Tools

- **`@tool` decorator** (`FunctionTool`): the JSON schema comes from the type hints and the docstring (Google or Sphinx), and the arguments are validated with Pydantic (also Pydantic models); invalid arguments are returned to the LLM as an error. Options: `name`, `description`, `strict`, `requires_approval`.
- **`ToolContext`**: a tool parameter typed `ToolContext` gets the conversation, the agent, the history and a per-conversation `state` dict shared with hooks.
- **Parallel tool calls**: tool calls returned in one LLM turn run concurrently (`parallel_tool_calls=True` by default); results keep the order of the calls.
- `max_tool_iterations` parameter (default 20) in `LLMAgent` and `LLMBehaviour`.
- **Persistent MCP sessions**: all tools of an MCP server share one connection, kept open between calls and reopened if it is lost (`MCPServerConfig.persistent=True` by default; `persistent=False` restores one connection per call). `LLMAgent.stop()` closes them.

#### Hooks, interrupts and approvals

- **Hooks** (`AgentHooks`, `hooks=` and `add_hook()`): `before_agent`/`after_agent`, `before_model`/`after_model` and `before_tool`/`after_tool`. A `before_*` hook that returns something skips the step; `after_*` hooks can replace the result.
- **Interrupts and tool approvals**: `ctx.interrupt(question)` pauses the conversation until a person answers (the tool runs again with the answer); `@tool(requires_approval=True | callable)` asks for approval before each call; `HumanInTheLoopTool(persistent=True)`. `interrupt_to`, `on_interrupt` and `get_pending_interrupts()` in `LLMAgent`. Other messages of a paused conversation get a "waiting for an answer" reply.

#### Conversations and persistence

- **Concurrent conversations**: `LLMAgent` now processes messages from different conversations concurrently (one task per message, a FIFO lock per conversation keeps each conversation in order). Disable with `concurrent_conversations=False`. `LLMBehaviour.wait_pending()` waits for in-flight messages; pending tasks are cancelled when the behaviour ends.
- **Soft/hard timeouts** (`soft_timeout`, `hard_timeout`) for the tool-call loop and the whole message processing.
- **Persistence**: `conversation_store=` with `InMemoryConversationStore`, `SQLiteConversationStore` and `RedisConversationStore` (`spade_llm[redis]`). Conversations (history, `ctx.state`, limits, usage) and pending interrupts survive a restart. `max_conversations` keeps only the most recently used conversations in memory; `forget_conversation()`.
- `get_current_conversation_id()` utility (a `ContextVar` set while a message is processed).
- `ChatAgent.ask()`, `ChatAgent.new_conversation()`, `on_stream_chunk`, and answers to the questions of interrupts (the next message of the user answers them).

#### Streaming and observability

- **Streaming**: `stream=True` sends the text of the answers while the LLM generates it (`message_type="llm_stream"` messages with `stream_id` and `seq`, grouped every `stream_interval` seconds); `LLMProvider.stream_llm_response()`.
- **Usage and cost**: providers return `usage`, `cost`, `response_model`, `response_id` and `finish_reason`; `get_usage(conversation_id)` gives the LLM calls, tokens and cost per conversation or in total (`Usage`).
- **OpenTelemetry tracing** (`spade_llm[otel]`): `invoke_agent`, `chat {model}` and `execute_tool {name}` spans with the GenAI semantic conventions. The trace context travels in the XMPP message metadata (W3C `traceparent`), so the work of several agents is one trace.

#### Testing, examples and guides

- **`ScriptedProvider`** and `tool_call()`: scripted LLM answers for tests and examples.
- Numbered examples (`examples/01_hello.py` ... `10_distributed.py`) that run with an embedded XMPP server and a scripted LLM (or a real one with `--model` and `--base-url`, e.g. `--model ollama/llama3.2 --base-url http://localhost:11434`); the CI runs them. The previous examples are in `examples/showcases/`: they take the same `--model` and `--base-url` options (and `--embedding-model` the RAG ones), start their own XMPP server, and `examples/showcases/run.py` lists and launches them. In `.env`, `LLM_MODEL` and `EMBEDDING_MODEL` are now `SPADE_LLM_MODEL` and `SPADE_LLM_EMBEDDING_MODEL`, with `SPADE_LLM_BASE_URL`.
- Examples `11_agent_as_tool.py`, `12_coordinator.py`, `13_handoff_swarm.py` and `14_directory.py`, and the guide "Multi-Agent Patterns".
- Examples `15_mcp_server.py` and `16_a2a.py`, and the guide "Protocols: MCP Server and A2A".
- Example `17_workflow.py` and the guide "Workflows".
- Guides for hooks, persistence, streaming, observability and testing.

### Changed

- Requires SPADE >= 4.2.0. Supports Python 3.11 to 3.14.
- Dependencies: `litellm>=1.81.0` (excluding the compromised 1.82.7 and 1.82.8), `mcp>=1.21.2` (1.x and 2.x). Removed the direct `pyjabber` dependency.
- **`CoordinatorAgent` rewritten** on top of the requests between agents: each conversation of the coordinator is a coordination of its own (its tasks for a subagent share the thread `<conversation>:<subagent>`), the answers are received without polling, conversations and parallel tasks run concurrently, and the answer goes to whoever sent the task without needing `complete_task` (kept, now optional). `discover_subagents=True` uses the agents of the directory; `list_subagents` shows their descriptions. `coordination_session` is deprecated and ignored, and `CoordinationContextManager` is deprecated.
- Default timeouts: `ChatAgent` waits 120 s for a response (was 10 s); stdio MCP `read_timeout_seconds` is 60 s (was 5 s).
- CI tests Python 3.11 to 3.14 on Linux, macOS and Windows, plus MCP 1.x.
- Tool results that are not strings are sent to the LLM as JSON (they were sent with `str()`).
- The "Custom Tools" tutorial now builds tools with `@tool` (type hints, docstrings, Pydantic validation and `ToolContext`); `LLMTool` is shown as the low-level option.
- Documentation fixes: the API reference lists all the parameters of `LLMAgent`, `LLMBehaviour`, `ContextManager`, `LLMTool` and `HumanInTheLoopTool`; the memory reference matches the code (no `initialize()`/`update_memory()`, real tool schemas, `SQLiteMemoryBackend`); RAG examples use the real `VectorStoreRetriever`, `RetrievalTool`, `RetrievalAgent` and `Chroma` APIs.

### Fixed

- After an error or a timeout, a conversation ignored all its next messages without replying (e.g. `ChatAgent.ask()` waited until its timeout). Now the next message goes on with the conversation, and the tool calls that did not finish get an error as result, so the history stays valid for the LLM. A conversation ended by a termination marker or by its limit of interactions still ignores the next messages.
- Messages were silently dropped: the deduplication used `Message.id`, which is `id(msg)` and is reused by Python once a message is freed. Removed from `LLMBehaviour` and `RetrievalBehaviour`.
- Gemini thought signatures (#20): the assistant message with tool calls is kept as returned by the provider (`provider_specific_fields`, `thinking_blocks`), so multi-turn tool calling works with Gemini 2.5/3.
- `Event loop is closed` warning at exit (#21), fixed in LiteLLM >= 1.81.
- Tools were registered twice in the behaviour when added with `LLMAgent.add_tool()`.
- MCP 2.x support (new Streamable HTTP client, float timeouts, snake_case models) while keeping MCP 1.x working.
- Extra keyword arguments (e.g. `port`) of `LLMAgent`, `ChatAgent` and `RetrievalAgent` are passed to the SPADE `Agent`; unknown ones are logged and ignored.
- Error replies no longer include exception details (they are logged instead).
- The memory tool stores interactions in the current conversation instead of the last one seen.
- `asyncio.get_event_loop()` and `asyncio.iscoroutinefunction()` replaced (deprecated in Python 3.12/3.14); async callables with `__call__` are supported as tools and guardrails.
- Message metadata is copied when a message is processed, so routing sees the original metadata.
- `ChatAgent` started a new conversation with every message (the messages had no thread), so the target agent did not remember the session. Now a session is one conversation (`thread`).
- `ChatAgent` no longer polls: it waits for the messages to send and for the answers, and stops at once.
- The human expert web interface sends the answer in the `<thread>` element, so persistent questions are matched.
- `LLMAgent.add_input_guardrail()`/`add_output_guardrail()` added the guardrail twice when the agent was created with guardrails. The settings of `LLMAgent` (`reply_to`, `soft_timeout`, `output_schema`, guardrails...) are now kept only by its behaviour, so changing them on the agent takes effect.
- `agent_base_memory=(True, ":memory:")` (and `AgentBaseMemory(memory_path=":memory:")`) created a directory called `:memory:` with a database on disk; it now keeps the database in RAM. `SQLiteMemoryBackend(":memory:")` lost the data in `get_recent_memories()`, `delete_memory()`, `get_memory_stats()` and when updating the access of a memory (they opened a new, empty database).
- The `SPADE_LLM_MEMORY_PATH` environment variable is now used as the default directory of both memories (it was documented but ignored).
- With an OpenAI-compatible server whose model names have no provider prefix (a LiteLLM proxy, vLLM...), LiteLLM printed a "Provider List" banner on every call while computing the cost. The cost is now computed with the provider of the configured model; unknown models report no cost, silently.

## [0.3.0] - 2026-03-31

### Added

- **LiteLLM Provider Migration**: Unified `LLMProvider` powered by LiteLLM, supporting all LiteLLM-compatible models (OpenAI, Anthropic, Hugging Face, LM Studio, vLLM, etc.) through a single interface with `model="provider/model"` format.
- **RAG System**:
  - Document model with serialization support.
  - Document loaders: `TextLoader`, `DirectoryLoader`.
  - Text splitters: `CharacterTextSplitter`, `RecursiveCharacterTextSplitter`.
  - Vector stores: abstract `VectorStore` with optional `Chroma` (ChromaDB) backend.
  - Retrievers: `VectorStoreRetriever` for semantic similarity search.
  - `RetrievalAgent` and `RetrievalBehaviour` for SPADE-integrated document retrieval.
  - `RetrievalTool` enabling LLM agents to query retrieval agents via XMPP.
- **Structured Outputs**: Structured output generation using Pydantic models.
  - `ReadyForStructuredOutputTool` signal tool injection when using both tools and structured output.
  - `output_schema` parameter in `LLMProvider` and `LLMAgent`.
- **Parallel Subagents**: Coordinator can now manage multiple subagents in parallel, configurable per-subagent response timeouts.
- **OpenTelemetry Support**: Conversation metadata handling with session and conversation IDs.
- **New examples**: `rag_system_ollama_chroma.py`, `rag_vs_no_rag.py`, `coordinator_params_predict/`.

### Changed

- **Breaking**: Replaced individual provider classes with a single `LLMProvider` backed by LiteLLM. Old provider-specific classes are no longer available.
- **Breaking**: `BaseLLMProvider.get_llm_response()` now returns a dict with `text`, `tool_calls`, and `structured` keys instead of the previous format.
- Migrated build system from `setup.py` to `pyproject.toml` with `hatchling`.
- Replaced `Makefile` with `Justfile` (using `just` command runner).
- Replaced `flake8` + `black` + `isort` with `ruff` for linting and formatting.
- Updated all CI workflows to use `uv` package manager.
- Restructured docs directory from `docs/docs/` to `docs/`.
- Restricted Python version support to `>=3.11, <3.13`.
- Updated `pyjabber>=0.4.1` (0.4.0 had Python 3.12+ f-string syntax issues).
- MCP adapter class names simplified (removed transport prefix for clarity).
- Updated example scripts: removed `_example` suffix, added automated CLI listing, standardized configuration.

### Removed

- `setup.py`, `requirements.txt`, `requirements_dev.txt`, `MANIFEST.in`, `override.txt`, `tox.ini`.
- Individual LLM provider implementations (replaced by LiteLLM-based `LLMProvider`).

## [0.2.0] - 2025-10-02

- Added new examples, CoordinatorAgent, and adapted tests and documentation.

## [0.1.1] - 2025-08-10

- Modified documentation and examples.

## [0.1.0] - 2025-07-30

- Initial release.

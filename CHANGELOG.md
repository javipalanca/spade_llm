# Changelog

## [Unreleased]

### Added

- **Concurrent conversations**: `LLMAgent` now processes messages from different conversations concurrently (one task per message, a FIFO lock per conversation keeps each conversation in order). Disable with `concurrent_conversations=False`. `LLMBehaviour.wait_pending()` waits for in-flight messages; pending tasks are cancelled when the behaviour ends.
- **Parallel tool calls**: tool calls returned in one LLM turn run concurrently (`parallel_tool_calls=True` by default); results keep the order of the calls.
- `max_tool_iterations` parameter (default 20) in `LLMAgent` and `LLMBehaviour`.
- **Soft/hard timeouts** (`soft_timeout`, `hard_timeout`) for the tool-call loop and the whole message processing.
- **Persistent MCP sessions**: all tools of an MCP server share one connection, kept open between calls and reopened if it is lost (`MCPServerConfig.persistent=True` by default; `persistent=False` restores one connection per call). `LLMAgent.stop()` closes them.
- `get_current_conversation_id()` utility (a `ContextVar` set while a message is processed).

### Fixed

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
- `CoordinatorAgent` processes one message at a time (its coordination state is shared).

### Changed

- Requires SPADE >= 4.2.0. Supports Python 3.11 to 3.14.
- Dependencies: `litellm>=1.81.0` (excluding the compromised 1.82.7 and 1.82.8), `mcp>=1.21.2` (1.x and 2.x). Removed the direct `pyjabber` dependency.
- Default timeouts: `ChatAgent` waits 120 s for a response (was 10 s); stdio MCP `read_timeout_seconds` is 60 s (was 5 s).
- CI tests Python 3.11 to 3.14 on Linux, macOS and Windows, plus MCP 1.x.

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

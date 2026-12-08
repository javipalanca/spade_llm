# Guides

Comprehensive guides for SPADE_LLM features and concepts.

## Core Concepts

- **[Architecture](architecture.md)** - System components and design
- **[Providers](providers.md)** - LLM provider configuration and usage
- **[Tools System](tools-system.md)** - Function calling: `@tool`, validation and tool context
- **[Hooks](hooks.md)** - Callbacks before and after each message, LLM call and tool call
- **[Structured Output](structured-output.md)** - Type-safe structured responses with Pydantic schemas
- **[RAG System](rag-system.md)** - Retrieval-Augmented Generation with multi-agent collaboration
- **[Context Management](context-management.md)** - Advanced context control and message management
- **[Memory System](memory.md)** - Dual memory architecture for agent learning and conversation continuity
- **[Memory Architecture](memory-architecture.md)** - Detailed memory system architecture and diagrams
- **[Multi-Agent Patterns](multi-agent.md)** - Agents as tools, handoffs and swarms, and the directory of agents
- **[Coordinator Agent](coordinator-agent.md)** - An LLM that splits a task among its subagents
- **[Workflows](workflows.md)** - Fixed steps (sequential, parallel, loops, routes) with a shared state, checkpoints and human approvals
- **[Conversations](conversations.md)** - Conversation lifecycle and management
- **[MCP](mcp.md)** - Model context protocol integration
- **[Protocols](protocols.md)** - SPADE agents as an MCP server, and the A2A bridge (Agent2Agent protocol)
- **[Human-in-the-Loop](human-in-the-loop.md)** - Human experts, interrupts and tool approvals
- **[Persistence](persistence.md)** - Conversations that survive restarts (SQLite, Redis)
- **[Streaming](streaming.md)** - Answers shown while the LLM writes them
- **[Observability](observability.md)** - Tokens, cost and distributed OpenTelemetry traces
- **[Testing Agents](testing.md)** - Tests without an LLM with `ScriptedProvider`
- **[Guardrails](guardrails.md)** - Content filtering and safety controls
- **[Routing](routing.md)** - Message routing and multi-agent workflows

## Usage Patterns

Each guide covers:
- Core concepts and configuration
- Common usage patterns
- Best practices and troubleshooting
- Complete code examples

## Next Steps

- **[API Reference](../reference/index.md)** - Detailed API documentation
- **[Examples](../reference/examples.md)** - Working code examples

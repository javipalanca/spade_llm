# Protocols API

See the [Protocols guide](../../guides/protocols.md).

## Gateway

::: spade_llm.protocols.GatewayAgent

## MCP server

::: spade_llm.protocols.create_mcp_server

::: spade_llm.protocols.run_mcp_server

::: spade_llm.protocols.serve_agents_mcp

## A2A

Needs the `a2a` extra: `pip install "spade_llm[a2a]"`.

### Server

::: spade_llm.protocols.a2a.A2AServer

::: spade_llm.protocols.a2a.SpadeAgentExecutor

::: spade_llm.protocols.a2a.serve_agent_a2a

### Client

::: spade_llm.protocols.a2a.RemoteA2AAgent

::: spade_llm.protocols.a2a.A2AAgentTool

::: spade_llm.protocols.a2a.A2AProxyAgent

### Cards and answers

::: spade_llm.protocols.a2a.to_a2a_card

::: spade_llm.protocols.a2a.from_a2a_card

::: spade_llm.protocols.a2a.response_text

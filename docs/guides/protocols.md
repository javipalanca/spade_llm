# Protocols: MCP Server and A2A

SPADE agents talk to each other through XMPP. Two standard protocols connect them
with the rest of the agent ecosystem:

| Protocol | Direction | What it gives |
|---|---|---|
| **MCP server** | outside → SPADE | Claude Desktop, IDEs and any MCP client use SPADE agents as tools |
| **A2A server** | outside → SPADE | Agents of other frameworks (ADK, LangGraph, CrewAI...) ask SPADE agents |
| **A2A client** | SPADE → outside | SPADE agents ask remote A2A agents, as tools or as one more agent in XMPP |

To use *external* MCP servers as tools of an agent, see the [MCP guide](mcp.md).

## The gateway agent

Clients that do not speak XMPP reach the agents through a `GatewayAgent`: a SPADE
agent with an XMPP account of its own. A request of a client becomes a message to an
agent, and the reply of that agent is the answer of the request.

```python
from spade_llm.protocols import GatewayAgent

gateway = GatewayAgent("gateway@localhost", "secret", timeout=120)
await gateway.start()

answer = await gateway.ask("assistant@localhost", "Hello", conversation_id="c1")
again = await gateway.ask("assistant@localhost", "What did I say?", conversation_id="c1")
```

- The requests of one client conversation to the same agent share a thread, so the
  agent keeps the context. Without `conversation_id`, each request is a new conversation.
- Any SPADE agent that answers in the thread of the message can be asked (an
  `LLMAgent` does), also several at the same time. If the agent hands the conversation
  off to another one, the answer of that one is the answer.
- `ask()` returns `None` if the answer does not arrive in time.
- `find_agents()` and `get_card()` read the [directory of agents](multi-agent.md#the-directory-of-agents).

The agents do not need any change: for them, the gateway is one more agent.

## SPADE agents as an MCP server

Each agent is a tool `ask_<agent>(message, conversation_id)` of an MCP server.

### From the command line

```bash
spade-llm mcp-serve --jid gateway@localhost --password secret \
    --agent "researcher@localhost=Answers questions about technology" \
    --agent writer@localhost
```

| Option | Meaning |
|---|---|
| `--jid`, `--password` | The XMPP account of the gateway (the password can also be in `SPADE_LLM_GATEWAY_PASSWORD`) |
| `--agent JID[=DESCRIPTION]` | An agent exposed as a tool (repeat it for several agents) |
| `--directory` | Also the tools `find_agents(query, skill)` and `ask_agent(jid, message, conversation_id)`, for the agents of the directory |
| `--transport stdio\|http` | stdio (the client starts the process, the default) or Streamable HTTP at `http://HOST:PORT/mcp` |
| `--host`, `--port` | Of the HTTP transport (default `127.0.0.1:8000`) |
| `--xmpp-port` | Port of the XMPP server (default 5222) |
| `--timeout` | Seconds to wait for an answer (default 120) |

The configuration of Claude Desktop (`claude_desktop_config.json`) for an XMPP server
in the same machine:

```json
{
  "mcpServers": {
    "spade": {
      "command": "spade-llm",
      "args": ["mcp-serve", "--jid", "gateway@localhost", "--directory"],
      "env": {"SPADE_LLM_GATEWAY_PASSWORD": "secret"}
    }
  }
}
```

With `--directory`, the client finds the agents itself: the agents that publish their
card (`LLMAgent(..., directory=True)`) can be asked, and nobody needs to list them.
Only the agents of the directory, or the ones given with `--agent`, can be asked.

### From code

```python
from spade_llm.protocols import GatewayAgent, create_mcp_server, run_mcp_server

gateway = GatewayAgent("gateway@localhost", "secret")
await gateway.start()

server = create_mcp_server(
    gateway,
    {"researcher@localhost": "Answers questions about technology"},  # or JIDs, or AgentCard objects
    directory=True,
)
await run_mcp_server(server, transport="http", port=8000)
```

`create_mcp_server` returns the server of the `mcp` SDK (`MCPServer` with mcp 2.x,
`FastMCP` with mcp 1.x), so it can be extended with more tools, resources or prompts.
When an agent does not answer in time, the tool returns an error that the MCP client
shows to its LLM.

## A2A: the Agent2Agent protocol

The bridge uses the official [`a2a-sdk`](https://github.com/a2aproject/a2a-python), an
optional extra:

```bash
pip install "spade_llm[a2a]"
```

### A SPADE agent as an A2A agent

`A2AServer` serves an agent, through a gateway: its card at
`/.well-known/agent-card.json` and the JSON-RPC endpoint at the URL of the server.

```python
from spade_llm.protocols import GatewayAgent
from spade_llm.protocols.a2a import A2AServer

gateway = GatewayAgent("gateway@localhost", "secret")
await gateway.start()

server = A2AServer(gateway, "planner@localhost", host="0.0.0.0", port=9999,
                   url="https://agents.example.com/planner/")
await server.start()   # serving until server.stop()
```

- **The A2A card** is made from the card of the agent in the
  [directory](multi-agent.md#the-directory-of-agents) (name, description, skills), if
  it published one; otherwise from its JID. Pass `card=AgentCard(...)` to give it.
- **An A2A context is one conversation** with the agent: the messages with the same
  `contextId` share a thread, so the agent remembers them.
- **Answers** are A2A messages with the text of the answer. If the agent does not
  answer in time, the message says so (`Error: ... did not answer within N seconds`).
- The server runs with uvicorn in the event loop of the agents; `url` is the public URL
  written in the card (by default `http://HOST:PORT/`).

The same from the command line:

```bash
spade-llm a2a-serve --jid gateway@localhost --password secret \
    --agent planner@localhost --port 9999
```

### A remote A2A agent as a tool

```python
from spade_llm.protocols.a2a import A2AAgentTool

planner = await A2AAgentTool.from_url("http://localhost:9999/")   # name and description from its card
assistant = LLMAgent("assistant@localhost", "secret", provider=provider, tools=[planner])
```

The requests of one conversation of the agent share an A2A context, so the remote
agent keeps the context (`keep_context=False` makes each call a new conversation).
Errors and timeouts are returned to the LLM as the result of the tool.

`A2AAgentTool(url, name=..., description=...)` builds the tool without reading the card.

### A remote A2A agent inside XMPP

`A2AProxyAgent` is a SPADE agent that answers with the answers of a remote A2A agent,
so the rest of the system uses it like any agent: with an `AgentTool`, from a
`CoordinatorAgent`, in a handoff, from the discovery tools...

```python
from spade_llm.protocols.a2a import A2AProxyAgent

proxy = A2AProxyAgent("planner@localhost", "secret", url="http://localhost:9999/", directory=True)
await proxy.start()
```

With `directory=True` it publishes a card made from the A2A card of the remote agent
(with its URL in `metadata["a2a_url"]`). A thread of messages is one A2A context, and
several requests are answered at the same time.

### Any A2A client

`RemoteA2AAgent` is the small client used by the tool and the proxy:

```python
from spade_llm.protocols.a2a import RemoteA2AAgent

remote = RemoteA2AAgent("http://localhost:9999/", timeout=120)
card = await remote.get_card()
answer = await remote.send("Plan two days in Valencia", context_id="trip")
```

The answer is the text of the message of the agent or, if it answers with a task, the
text of its artifacts (or of its last status).

### Current limits

- Text only: the files and data parts of A2A messages are not sent to the agents.
- No streaming: the answer is sent when it is complete (`capabilities.streaming` is false).
- The tasks are not cancelable, and there are no push notifications.

## Examples

- [15_mcp_server.py](https://github.com/javipalanca/spade_llm/blob/main/examples/15_mcp_server.py):
  an agent exposed as an MCP server, used from code and by an MCP client (`spade-llm mcp-serve`).
- [16_a2a.py](https://github.com/javipalanca/spade_llm/blob/main/examples/16_a2a.py):
  an agent served with A2A, an A2A client, a remote A2A agent as a tool and as a proxy.

See also the [Protocols API](../reference/api/protocols.md).

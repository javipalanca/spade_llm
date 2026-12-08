"""
15 · SPADE agents as an MCP server: Claude Desktop, IDEs and other MCP clients use them.

A gateway agent (``GatewayAgent``, with an XMPP account of its own) turns each
SPADE agent into a tool ``ask_<agent>(message, conversation_id)`` of an MCP server:
a call of the tool is a message to the agent, and its answer is the result. With
the same ``conversation_id`` the agent remembers the previous calls.

``spade-llm mcp-serve`` runs the gateway and the MCP server (stdio or HTTP). This is
the configuration of Claude Desktop for an XMPP server in this machine::

    {
      "mcpServers": {
        "spade": {
          "command": "spade-llm",
          "args": ["mcp-serve", "--jid", "gateway@localhost", "--agent", "researcher@localhost"],
          "env": {"SPADE_LLM_GATEWAY_PASSWORD": "secret"}
        }
      }
    }

Here the MCP client is another SPADE agent (any MCP client works the same way).

Run it::

    python examples/15_mcp_server.py
"""

import sys

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent, tool_call
from spade_llm.mcp import StdioServerConfig
from spade_llm.protocols import GatewayAgent, create_mcp_server


async def main():
    researcher = LLMAgent(
        "researcher@localhost",
        "secret",
        provider=make_provider(
            [
                "XMPP is an open protocol for messaging: SPADE agents use it to talk to each other.",
                "It was created in 1999 as Jabber, and standardised by the IETF in 2004.",
            ]
        ),
        system_prompt="You answer questions about technology in one or two sentences.",
        description="Answers questions about technology",
        skills=["research"],
    )
    await researcher.start()

    # 1. The MCP server in this process: its tools, called from code
    gateway = GatewayAgent("gateway@localhost", "secret")
    await gateway.start()
    server = create_mcp_server(gateway, [researcher.card()])
    for tool in await server.list_tools():
        print(f"MCP tool {tool.name}: {tool.description}")

    # 2. A real MCP client: an agent whose MCP server is ``spade-llm mcp-serve`` (stdio)
    mcp_serve = StdioServerConfig(
        name="spade",
        command=sys.executable,
        args=[
            "-m", "spade_llm", "mcp-serve",
            "--jid", "mcp-gateway@localhost", "--password", "secret",
            "--agent", "researcher@localhost=Answers questions about technology",
        ],
    )  # fmt: skip
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=make_provider(
            [
                tool_call("spade_ask_researcher", message="What is XMPP?", conversation_id="xmpp"),
                tool_call("spade_ask_researcher", message="When was it created?", conversation_id="xmpp"),
                "XMPP is the open messaging protocol of SPADE agents; it was created in 1999 as Jabber.",
            ]
        ),
        system_prompt="Use the researcher (an MCP tool) to answer.",
        mcp_servers=[mcp_serve],
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    await assistant.start()
    await user.start()

    question = "What is XMPP and when was it created?"
    print(f"\nuser      > {question}")
    print(f"assistant > {await user.ask(question, timeout=120)}")

    for agent in (user, assistant, gateway, researcher):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

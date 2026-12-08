"""
16 · A2A: SPADE agents talk with agents of other frameworks (Agent2Agent protocol).

The bridge uses the official ``a2a-sdk`` (``pip install "spade_llm[a2a]"``):

- ``A2AServer`` serves a SPADE agent as an A2A agent, through a gateway agent: its
  card is at ``/.well-known/agent-card.json`` and an A2A context is one
  conversation. ``spade-llm a2a-serve`` does the same from the command line.
- ``A2AAgentTool`` is a remote A2A agent used as a tool of an ``LLMAgent``.
- ``A2AProxyAgent`` brings a remote A2A agent into XMPP, as one more SPADE agent
  (with its card in the directory).

To run it without other frameworks, the remote A2A agent here is a SPADE agent
served with ``A2AServer``; an agent of ADK, LangGraph, CrewAI... is used the same way.

Run it::

    python examples/16_a2a.py
"""

import spade
from example_utils import choose_llm, make_provider

from spade_llm import LLMAgent, tool_call
from spade_llm.protocols import GatewayAgent

try:
    from spade_llm.protocols.a2a import A2AAgentTool, A2AProxyAgent, A2AServer, RemoteA2AAgent
except ImportError as error:
    A2AServer = None
    MISSING = str(error)


async def main():
    if A2AServer is None:
        print(MISSING)
        return

    # A SPADE agent served as an A2A agent at http://127.0.0.1:9999/
    planner = LLMAgent(
        "planner@localhost",
        "secret",
        provider=make_provider(
            [
                "Day 1: the old town and the cathedral. Day 2: the City of Arts and Sciences and the beach.",
                "Then add a third day: a boat trip in the Albufera and paella in El Palmar.",
                "Valencia in one day: the old town in the morning, the beach in the afternoon.",
            ]
        ),
        system_prompt="You plan short trips. Answer in one or two sentences.",
        description="Plans short trips",
        skills=["travel", "planning"],
        directory=True,
    )
    gateway = GatewayAgent("gateway@localhost", "secret")
    await planner.start()
    await gateway.start()
    server = A2AServer(gateway, "planner@localhost", port=9999)
    await server.start()

    # 1. Any A2A client: the card, and a conversation (an A2A context)
    remote = RemoteA2AAgent(server.url)
    card = await remote.get_card()
    print(f"A2A card at {server.url}: {card.name} - {card.description} - skills: {[s.name for s in card.skills]}")
    print(f"a2a client > {await remote.send('Plan two days in Valencia', context_id='trip')}")
    print(f"a2a client > {await remote.send('And a third day?', context_id='trip')}")

    # 2. A remote A2A agent as a tool of an LLMAgent
    planner_tool = await A2AAgentTool.from_url(server.url)
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=make_provider(
            [
                tool_call(planner_tool.name, message="Plan one day in Valencia"),
                lambda messages, tools: f"The planner says: {messages[-1]['content']}",
            ]
        ),
        system_prompt="Ask the planner (an A2A agent) and pass on its plan.",
        tools=[planner_tool],
    )
    await assistant.start()
    print(
        f"\nassistant (tool {planner_tool.name}) > {await gateway.ask('assistant@localhost', 'One day in Valencia?')}"
    )

    # 3. A remote A2A agent inside XMPP: a proxy, with its card in the directory
    proxy = A2AProxyAgent("remote-planner@localhost", "secret", url=server.url, directory=True)
    await proxy.start()
    proxy_card = await gateway.get_card("remote-planner@localhost")
    print(f"\ndirectory > {proxy_card.summary()} (A2A: {proxy_card.metadata['a2a_url']})")

    await server.stop()
    for agent in (proxy, assistant, gateway, planner):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

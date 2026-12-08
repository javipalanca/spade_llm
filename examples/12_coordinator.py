"""
12 · A coordinator: an LLM splits a task among its subagents.

``CoordinatorAgent`` gives its LLM tools to delegate to its subagents, one after
another (``send_to_agent``) or at the same time (``send_to_agents_parallel``), and
combines their answers into the answer for the user. Each conversation of the
coordinator is a coordination of its own: several users can be served at once,
and the subagents keep the context of each one.

Run it::

    python examples/12_coordinator.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, CoordinatorAgent, LLMAgent, tool_call

REQUEST = "Write a short note for the team about why we use XMPP in our agents."


async def main():
    researcher = LLMAgent(
        "researcher@localhost",
        "secret",
        provider=make_provider(
            ["XMPP: open standard, federated servers, presence, real-time messaging, works across networks."]
        ),
        system_prompt="Give the key facts about the topic you are asked, in one line.",
    )
    writer = LLMAgent(
        "writer@localhost",
        "secret",
        provider=make_provider(
            [
                "Team: our agents talk over XMPP because it is an open, federated standard with presence and "
                "real-time messaging, so agents on different networks can work together."
            ]
        ),
        system_prompt="Write a short, friendly note for a team with the facts you are given.",
    )
    coordinator = CoordinatorAgent(
        "coordinator@localhost",
        "secret",
        subagent_ids=["researcher@localhost", "writer@localhost"],
        provider=make_provider(
            [
                tool_call("send_to_agent", agent_id="researcher@localhost", message="Key facts about XMPP for agents"),
                tool_call(
                    "send_to_agent",
                    agent_id="writer@localhost",
                    message="Write a note for the team about why we use XMPP. Facts: open standard, federated "
                    "servers, presence, real-time messaging, works across networks.",
                ),
                "Here is the note: Team, our agents talk over XMPP because it is an open, federated standard "
                "with presence and real-time messaging, so agents on different networks can work together.",
            ]
        ),
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="coordinator@localhost", display_callback=quiet)
    for agent in (researcher, writer, coordinator, user):
        await agent.start()

    print(f"user        > {REQUEST}")
    print(f"coordinator > {await user.ask(REQUEST)}")

    for agent in (user, coordinator, writer, researcher):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

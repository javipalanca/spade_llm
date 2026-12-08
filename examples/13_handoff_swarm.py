"""
13 · Handoffs and swarms: agents pass the conversation to each other.

With a ``HandoffTool`` the LLM of an agent transfers the conversation to another
agent, which gets the history and answers the user from then on (the ChatAgent
follows it). Agents that can transfer to each other form a swarm: the
conversation goes to whoever knows best, with no central coordinator.

Here a triage agent sends billing questions to the billing agent, and the billing
agent sends technical questions to the support agent.

Run it::

    python examples/13_handoff_swarm.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, HandoffTool, LLMAgent, tool_call

SWARM_PROMPT = (
    "You are the {role} agent of a company. Answer the questions about {topic}. "
    "If the user asks about something else, transfer the conversation to the right agent."
)


async def main():
    triage = LLMAgent(
        "triage@localhost",
        "secret",
        provider=make_provider(
            [
                "Hello! I can help you or send you to the right team. What do you need?",
                tool_call("transfer_to_billing", note="The user was charged twice"),
            ]
        ),
        system_prompt=SWARM_PROMPT.format(role="triage", topic="the company in general"),
        tools=[
            HandoffTool("billing@localhost", description="invoices, payments and refunds"),
            HandoffTool("support@localhost", description="technical problems"),
        ],
    )
    billing = LLMAgent(
        "billing@localhost",
        "secret",
        provider=make_provider(
            [
                "I see the double charge: I have refunded one of them, you will get it in 3 days.",
                tool_call("transfer_to_support", note="The app crashes when paying"),
            ]
        ),
        system_prompt=SWARM_PROMPT.format(role="billing", topic="invoices, payments and refunds"),
        tools=[
            HandoffTool("support@localhost", description="technical problems"),
            HandoffTool("triage@localhost", description="anything else"),
        ],
    )
    support = LLMAgent(
        "support@localhost",
        "secret",
        provider=make_provider(["Please update the app to version 2.1: the crash when paying is fixed there."]),
        system_prompt=SWARM_PROMPT.format(role="support", topic="technical problems"),
        tools=[
            HandoffTool("billing@localhost", description="invoices, payments and refunds"),
            HandoffTool("triage@localhost", description="anything else"),
        ],
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="triage@localhost", display_callback=quiet)
    for agent in (triage, billing, support, user):
        await agent.start()

    for text in ("Hi", "I was charged twice for my order", "Also, the app crashes when I pay"):
        print(f"user    > {text}")
        answer = await user.ask(text)
        print(f"{str(user.last_response.sender).split('@')[0]:<7} > {answer}")

    print(f"\nThe user talks now with {user.target_agent_jid}")

    for agent in (user, support, billing, triage):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

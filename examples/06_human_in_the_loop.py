"""
06 · Human in the loop: tools that ask a person.

A tool can ask a question with ``ctx.interrupt()``, and a tool with
``requires_approval`` waits until a person approves the call. The conversation
pauses (it can be saved, see 04_persistence.py) and goes on when the answer
arrives. The questions go to the user by default, or to ``interrupt_to``
(e.g. a supervisor, who can answer from the web interface for experts).

Run it::

    python examples/06_human_in_the_loop.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent, ToolContext, tool, tool_call


@tool
def book_table(restaurant: str, ctx: ToolContext) -> str:
    """Book a table in a restaurant."""
    people = ctx.interrupt("For how many people?")
    return f"Table for {people} at {restaurant}, today at 21:00"


def large_payment(to: str, amount: float) -> bool:
    return amount > 100


@tool(requires_approval=large_payment)
def pay(to: str, amount: float) -> str:
    """Pay an amount in EUR."""
    return f"Paid {amount} EUR to {to}"


async def main():
    provider = make_provider(
        [
            tool_call("book_table", restaurant="La Pepica"),
            "Done: a table for 4 at La Pepica, today at 21:00.",
            tool_call("pay", to="La Pepica", amount=250),
            "The deposit of 250 EUR has been paid.",
        ]
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=provider,
        tools=[book_table, pay],
        system_prompt="You book restaurants for the user.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    await assistant.start()
    await user.start()

    # The answers of the user: to the assistant, or to its questions
    for text in ["Book a table at La Pepica", "4", "Pay the deposit of 250 EUR", "yes"]:
        print(f"user      > {text}")
        reply = await user.ask(text)
        if user.pending_question:
            print(f"question  > {reply}")
        else:
            print(f"assistant > {reply}")

    await user.stop()
    await assistant.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

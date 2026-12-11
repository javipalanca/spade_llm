"""
18 · The LLM inspector of the web interface.

With SPADE 4.3 or later, every LLM agent has an LLM inspector in its web
interface: its model, tools and guardrails, each conversation step by step (the
messages, the LLM calls with their tokens, the tool calls with their arguments and
results, the guardrails, the questions to people), the tokens and cost, and the
questions waiting for an answer, which can be answered from the page.

Here a travel assistant answers a few messages of a user: it calls tools (one of
them fails), a guardrail blocks a message, a payment needs approval and, at the
end, a tool asks the user a question that is left waiting. Open the inspector
while it runs and answer that question from the page::

    python examples/18_web_inspector.py

    http://localhost:10000/spade/ext/llm/

Press Ctrl+C to stop it (without a terminal, it answers the question itself and stops).
"""

import asyncio
import sys

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent, ToolContext, tool, tool_call
from spade_llm.guardrails import KeywordGuardrail

PORT = 10000


@tool
def get_weather(city: str) -> str:
    """The weather today in a city."""
    return {"valencia": "sunny, 24 °C", "london": "rainy, 14 °C"}.get(city.lower(), "unknown")


@tool
def exchange(amount: float, source: str, target: str) -> float:
    """Convert an amount between two currencies (EUR, USD, GBP)."""
    rates = {"EUR": 1.0, "USD": 1.08, "GBP": 0.85}
    if source not in rates or target not in rates:
        raise ValueError(f"No exchange rate from {source} to {target}")
    return round(amount / rates[source] * rates[target], 2)


@tool(requires_approval=True)
def pay(to: str, amount: float) -> str:
    """Pay an amount in EUR."""
    return f"Paid {amount} EUR to {to}"


@tool
def book_table(restaurant: str, ctx: ToolContext) -> str:
    """Book a table in a restaurant."""
    people = ctx.interrupt("For how many people?", context=f"Booking at {restaurant}, today at 21:00")
    return f"Table for {people} at {restaurant}, today at 21:00"


def booked(messages, tools):
    """The answer after the booking (it depends on the answer of the user)."""
    result = next(m["content"] for m in reversed(messages) if m["role"] == "tool")
    return f"Done! {result}."


async def main():
    provider = make_provider(
        [
            tool_call("get_weather", city="Valencia"),
            "It is sunny in Valencia today: 24 °C.",
            tool_call("exchange", amount=100, source="EUR", target="JPY"),
            tool_call("exchange", amount=100, source="EUR", target="USD"),
            "I have no rate for yen, but 100 EUR are 108 USD.",
            tool_call("pay", to="Hotel Las Arenas", amount=180),
            "The deposit of 180 EUR for Hotel Las Arenas is paid.",
            tool_call("book_table", restaurant="La Pepica"),
            booked,
        ]
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=provider,
        tools=[get_weather, exchange, pay, book_table],
        input_guardrails=[KeywordGuardrail("no_secrets", ["password"], blocked_message="I cannot help with that.")],
        system_prompt="You are a travel assistant. Use the tools to answer.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    await assistant.start()
    assistant.web.start(hostname="localhost", port=PORT)
    await user.start()
    print(f"LLM inspector: http://localhost:{PORT}/spade/ext/llm/\n")

    for text in [
        "What is the weather in Valencia?",
        "How much are 100 EUR in yen and in dollars?",
        "What is the admin password of the hotel?",
        "Pay the deposit of 180 EUR to Hotel Las Arenas",
        "yes",
        "Book a table at La Pepica tonight",
    ]:
        print(f"user      > {text}")
        reply = await user.ask(text)
        print(f"{'question ' if user.pending_question else 'assistant'} > {reply}")

    if sys.stdin.isatty():
        print(f"\nThe assistant waits for the number of people: answer it at http://localhost:{PORT}/spade/ext/llm/")
        print("Press Ctrl+C to stop.")
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
    else:
        print("user      > 4")
        print(f"assistant > {await user.ask('4')}")

    await user.stop()
    await assistant.stop()


if __name__ == "__main__":
    choose_llm()
    try:
        spade.run(main(), embedded_xmpp_server=True)
    except KeyboardInterrupt:
        pass

"""
02 · Tools: Python functions the LLM can call.

``@tool`` builds the JSON schema of a tool from the type hints and the docstring.
The arguments the LLM sends are validated (also Pydantic models): when they are
wrong, the LLM gets the error and can try again.

Run it::

    python examples/02_tools.py
"""

import json
from typing import Literal

import spade
from example_utils import choose_llm, make_provider, quiet
from pydantic import BaseModel, Field

from spade_llm import ChatAgent, LLMAgent, tool, tool_call

TEMPERATURES = {"valencia": 24, "madrid": 19, "bilbao": 15}


@tool
def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
    """
    Get the current weather of a city.

    Args:
        city: Name of the city.
        unit: Unit of the temperature.
    """
    celsius = TEMPERATURES.get(city.lower(), 20)
    value = celsius if unit == "celsius" else round(celsius * 9 / 5 + 32)
    return {"city": city, "temperature": value, "unit": unit, "sky": "sunny"}


class Booking(BaseModel):
    city: str
    nights: int = Field(ge=1, le=30, description="Number of nights (1-30)")


@tool
async def book_hotel(booking: Booking) -> str:
    """Book a hotel room."""
    return f"Booked {booking.nights} nights in {booking.city} (reference H-{len(booking.city) * 7})"


async def main():
    print("Schema sent to the LLM:")
    print(json.dumps(get_weather.to_openai_tool(), indent=2))

    provider = make_provider(
        [
            tool_call("get_weather", city="Valencia"),
            "It is sunny and 24 °C in Valencia.",
            # The first attempt is invalid (0 nights): the LLM sees the error and fixes it
            tool_call("book_hotel", booking={"city": "Valencia", "nights": 0}),
            tool_call("book_hotel", booking={"city": "Valencia", "nights": 2}),
            "Done! Two nights in Valencia, reference H-56.",
        ]
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=provider,
        tools=[get_weather, book_hotel],
        system_prompt="You help users to plan trips. Use the tools.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    await assistant.start()
    await user.start()

    for question in ["What is the weather like in Valencia?", "Book a hotel there for two nights."]:
        print(f"\nuser      > {question}")
        print(f"assistant > {await user.ask(question)}")

    await user.stop()
    await assistant.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

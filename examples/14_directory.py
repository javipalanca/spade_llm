"""
14 · The directory of agents: agent cards in PubSub and discovery.

With ``directory=True`` an agent publishes its card (description, skills and
tools) in the PubSub service of the XMPP server when it starts, and removes it
when it stops. Other agents find it there: from code with ``find_agents()``, or
their LLM with the ``find_agents`` and ``ask_agent`` tools of
``discovery_tools()``. Nobody needs to know the address of the others in advance.

Run it::

    python examples/14_directory.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent, discovery_tools, tool, tool_call


@tool
def forecast(city: str) -> str:
    """The weather forecast for tomorrow in a city."""
    return f"Tomorrow in {city}: sunny, 24 °C"


async def main():
    weather = LLMAgent(
        "weather@localhost",
        "secret",
        provider=make_provider([tool_call("forecast", city="Valencia"), "Tomorrow in Valencia: sunny, 24 °C."]),
        system_prompt="Answer questions about the weather with the forecast tool.",
        tools=[forecast],
        description="Weather forecasts for any city",
        skills=["weather", "forecast"],
        directory=True,
    )
    translator = LLMAgent(
        "translator@localhost",
        "secret",
        provider=make_provider(["(translation)"]),
        description="Translates texts between Spanish and English",
        skills=["translation"],
        directory=True,
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=make_provider(
            [
                tool_call("find_agents", query="weather"),
                tool_call("ask_agent", agent="weather@localhost", message="Weather tomorrow in Valencia?"),
                "Tomorrow it will be sunny in Valencia, with 24 °C.",
            ]
        ),
        system_prompt="Find in the directory the agents that can answer the user, and ask them.",
        tools=discovery_tools(),
        description="A general assistant",
        directory=True,
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    for agent in (weather, translator, assistant, user):
        await agent.start()

    print("The directory:")
    for card in await assistant.find_agents():
        print(f"  {card.summary()}")
    print(f"Agents with the skill 'translation': {[c.jid for c in await assistant.find_agents(skill='translation')]}\n")

    question = "Will it rain tomorrow in Valencia?"
    print(f"user      > {question}")
    print(f"assistant > {await user.ask(question)}")

    for agent in (user, assistant, translator, weather):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

"""
Tool Calling Example

Demonstrates tool calling with SPADE agents and a local model (Ollama).

Run it (with a model that supports tools)::

    python examples/showcases/ollama_with_tools.py --model ollama/llama3.2 --base-url http://localhost:11434
"""

from datetime import datetime

import spade
from showcase_utils import make_provider, parse_args

from spade_llm.agent import ChatAgent, LLMAgent
from spade_llm.tools import LLMTool


# Simple tool functions
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_weather(city: str) -> str:
    """Get simulated weather for a city."""
    weather_data = {
        "madrid": "22C, sunny",
        "london": "15C, cloudy",
        "new york": "18C, rainy",
        "tokyo": "25C, clear",
    }
    return weather_data.get(city.lower(), f"No data for {city}")


async def main(args):
    print("=== Tool Calling Example ===\n")

    tools = [
        LLMTool(
            name="get_current_time",
            description="Get current date and time",
            parameters={"type": "object", "properties": {}, "required": []},
            func=get_current_time,
        ),
        LLMTool(
            name="get_weather",
            description="Get weather for a city",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
            func=get_weather,
        ),
    ]

    llm_agent = LLMAgent(
        jid="llm_agent@localhost",
        password="llm_pass",
        provider=make_provider(args),
        system_prompt="You are a helpful assistant. Use tools to answer questions about time and weather.",
        tools=tools,
    )

    await llm_agent.start()
    print("LLM agent started: llm_agent@localhost")

    chat = ChatAgent(
        jid="user@localhost",
        password="user_pass",
        target_agent_jid="llm_agent@localhost",
    )

    await chat.start()
    print("Chat agent started: user@localhost")

    print("\nTry: 'What time is it?' or 'Weather in Madrid'")
    print("Type 'exit' to quit.\n")

    await chat.run_interactive()

    await chat.stop()
    await llm_agent.stop()
    print("Agents stopped.")


if __name__ == "__main__":
    spade.run(main(parse_args()), embedded_xmpp_server=True)

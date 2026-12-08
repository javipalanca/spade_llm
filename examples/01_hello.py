"""
01 · Hello: an LLM agent and a chat agent.

The user talks with the assistant through a ChatAgent. All the messages of the
session belong to one conversation, so the assistant remembers what was said.

Run it (it starts its own XMPP server)::

    python examples/01_hello.py

It uses scripted answers. To try it with a real LLM, give a LiteLLM model name::

    OPENAI_API_KEY=sk-... python examples/01_hello.py --model openai/gpt-4o-mini
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent


async def main():
    provider = make_provider(
        [
            "Hello Ana! I am an assistant running in a SPADE agent. How can I help you?",
            "SPADE is a Python platform for multi-agent systems where agents talk over XMPP.",
            "Your name is Ana.",
        ]
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=provider,
        system_prompt="You are a helpful assistant. Answer in one or two sentences.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)

    await assistant.start()
    await user.start()

    for question in ["Hi! I am Ana.", "What is SPADE?", "Do you remember my name?"]:
        print(f"user      > {question}")
        print(f"assistant > {await user.ask(question)}")

    await user.stop()
    await assistant.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

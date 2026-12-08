"""
07 · Streaming: see the answer while it is written.

With ``stream=True`` the agent sends the text while the LLM generates it
(``message_type="llm_stream"`` messages) and then the whole answer. ChatAgent
prints it as it arrives (or gives it to ``on_stream_chunk``).

Run it::

    python examples/07_streaming.py
"""

import spade
from example_utils import choose_llm, make_provider

from spade_llm import ChatAgent, LLMAgent

STORY = (
    "Once upon a time, in a city by the sea, a small agent learned to talk with other agents. "
    "Every morning it sent a message, and every evening it received an answer. "
    "One day it realised that together they could solve any problem."
)


async def main():
    provider = make_provider([STORY], stream_delay=0.05)
    writer = LLMAgent(
        "writer@localhost",
        "secret",
        provider=provider,
        stream=True,
        stream_interval=0.1,
        system_prompt="You write very short stories.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="writer@localhost")
    await writer.start()
    await user.start()

    await user.ask("Tell me a short story about agents.")

    await user.stop()
    await writer.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

"""
04 · Persistence: conversations that survive a restart.

With a ``conversation_store`` (SQLite here; also in memory or Redis) each
conversation is saved after every message. A new agent with the same store
continues the conversations where they were.

Run it::

    python examples/04_persistence.py
"""

import tempfile
from pathlib import Path

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent, SQLiteConversationStore


def remember(messages, tools):
    """Scripted LLM: answers from what the user said in the conversation."""
    said = " ".join(m["content"] or "" for m in messages if m["role"] == "user")
    if "What do I like" in messages[-1]["content"]:
        return "You like sailing and paella." if "sailing" in said else "I do not know yet."
    return "Noted!"


async def main():
    database = Path(tempfile.mkdtemp()) / "conversations.db"

    def make_assistant():
        return LLMAgent(
            "assistant@localhost",
            "secret",
            provider=make_provider(default=remember),
            conversation_store=SQLiteConversationStore(str(database)),
            system_prompt="You remember what the user tells you.",
        )

    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    await user.start()

    assistant = make_assistant()
    await assistant.start()
    for text in ["I like sailing.", "And paella."]:
        print(f"user      > {text}")
        print(f"assistant > {await user.ask(text)}")

    print("\n... the assistant stops and starts again (a new agent, the same database) ...\n")
    await assistant.stop()
    assistant = make_assistant()
    await assistant.start()

    question = "What do I like?"
    print(f"user      > {question}")
    print(f"assistant > {await user.ask(question)}")
    print(f"\nSaved conversations: {await assistant.conversation_store.list_conversations()}")

    await user.stop()
    await assistant.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

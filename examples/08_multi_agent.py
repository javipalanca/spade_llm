"""
08 · Multi-agent: a pipeline of LLM agents.

Each agent sends its answer to the next one with ``reply_to``: the user writes
to the translator, the translator gives the English text to the summarizer, and
the summarizer answers the user. Agents are just XMPP addresses: they can be on
different machines (see 10_distributed.py).

Run it::

    python examples/08_multi_agent.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent

TEXT = (
    "SPADE es una plataforma para sistemas multiagente escrita en Python. Los agentes se comunican "
    "mediante XMPP, pueden tener comportamientos concurrentes y ahora también pueden usar modelos de "
    "lenguaje para razonar, llamar a herramientas y colaborar entre ellos."
)


async def main():
    translator = LLMAgent(
        "translator@localhost",
        "secret",
        provider=make_provider(
            [
                "SPADE is a multi-agent systems platform written in Python. The agents communicate "
                "through XMPP, can have concurrent behaviours and now they can also use language models "
                "to reason, call tools and collaborate with each other."
            ]
        ),
        reply_to="summarizer@localhost",
        system_prompt="Translate the text to English. Answer only with the translation.",
    )
    summarizer = LLMAgent(
        "summarizer@localhost",
        "secret",
        provider=make_provider(["SPADE: Python multi-agent platform over XMPP, now with LLM-powered agents."]),
        reply_to="user@localhost",
        system_prompt="Summarize the text in one line.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="translator@localhost", display_callback=quiet)
    for agent in (translator, summarizer, user):
        await agent.start()

    print(f"user       > {TEXT}")
    summary = await user.ask(TEXT)
    print(f"summarizer > {summary}  (from {user.last_response.sender})")

    for agent in (user, summarizer, translator):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

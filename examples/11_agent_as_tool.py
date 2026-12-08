"""
11 · Agents as tools: an LLM asks other agents and uses their answers.

``AgentTool`` turns another agent into a tool: the LLM of the assistant decides
when to ask it, gets its answer and goes on. The answer is received without
polling, and several agents can be asked at the same time (parallel tool calls).
The questions of one conversation to the same agent share a thread, so that agent
remembers what it was asked before.

Unlike 08_multi_agent.py (a fixed pipeline), here the LLM chooses which agents to
ask and what to do with their answers.

Run it::

    python examples/11_agent_as_tool.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import AgentTool, ChatAgent, LLMAgent, tool_call

TEXT = "Los agentes de SPADE se comunican mediante XMPP y ahora pueden razonar con modelos de lenguaje."


async def main():
    translator = LLMAgent(
        "translator@localhost",
        "secret",
        provider=make_provider(
            ["SPADE agents communicate through XMPP and now can reason with language models.", "Hello, world"]
        ),
        system_prompt="Translate the text to English. Answer only with the translation.",
    )
    critic = LLMAgent(
        "critic@localhost",
        "secret",
        provider=make_provider(["Clear and correct. It could say what XMPP is."]),
        system_prompt="Review the text you get: say in one line if it is clear and correct.",
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=make_provider(
            [
                # Both agents are asked at the same time
                [
                    tool_call("ask_translator", message=TEXT),
                    tool_call("ask_critic", message=TEXT),
                ],
                "In English: 'SPADE agents communicate through XMPP and now can reason with language "
                "models.' The reviewer finds it clear and correct, and suggests explaining what XMPP is.",
            ]
        ),
        system_prompt=(
            "You help with texts in Spanish. Ask the translator for the English version and the critic "
            "for a review, then answer with both."
        ),
        tools=[
            AgentTool("translator@localhost", description="Translates texts to English"),
            AgentTool("critic@localhost", description="Reviews texts"),
        ],
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    for agent in (translator, critic, assistant, user):
        await agent.start()

    print(f"user      > {TEXT}")
    print(f"assistant > {await user.ask(TEXT)}")

    # An agent can also ask another one from code
    answer = await assistant.ask_agent("translator@localhost", "Hola, mundo")
    print(f"\nassistant.ask_agent('translator@localhost', 'Hola, mundo') -> {answer!r}")

    for agent in (user, assistant, critic, translator):
        await agent.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

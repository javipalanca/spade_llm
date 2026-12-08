"""
LangChain Tools Example

Demonstrates using LangChain tools (DuckDuckGo search, Wikipedia) with SPADE agents.

Needs: pip install 'spade_llm[langchain]' ddgs wikipedia

Run it::

    python examples/showcases/langchain_tools.py --model openai/gpt-4o-mini
"""

import spade
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from showcase_utils import make_provider, parse_args

from spade_llm.agent import ChatAgent, LLMAgent
from spade_llm.tools import LangChainToolAdapter


async def main(args):

    tools = [
        LangChainToolAdapter(DuckDuckGoSearchRun()),
        LangChainToolAdapter(WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
    ]

    provider = make_provider(args)

    smart_agent = LLMAgent(
        jid="smart@localhost",
        password="smart_pass",
        provider=provider,
        system_prompt="You are a helpful assistant with web search and Wikipedia access. Use them for up-to-date information.",
        tools=tools,
    )

    await smart_agent.start()
    print("Smart agent started: smart@localhost")

    chat = ChatAgent(
        jid="human@localhost",
        password="human_pass",
        target_agent_jid="smart@localhost",
    )

    await chat.start()
    print("Chat agent started: human@localhost")
    print("Available tools: DuckDuckGo Search, Wikipedia")
    print("Type 'exit' to quit.\n")

    await chat.run_interactive()

    await chat.stop()
    await smart_agent.stop()
    print("Agents stopped.")


if __name__ == "__main__":
    spade.run(main(parse_args()), embedded_xmpp_server=True)

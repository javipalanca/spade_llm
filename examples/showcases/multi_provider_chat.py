"""
Multi-Provider Chat Example

Shows how to use different LLM providers with SPADE agents: the same chat with
any model that LiteLLM knows (OpenAI, Anthropic, Ollama, LM Studio, vLLM...).

Run it::

    python examples/showcases/multi_provider_chat.py --model openai/gpt-4o-mini
    python examples/showcases/multi_provider_chat.py --model anthropic/claude-haiku-4-5
    python examples/showcases/multi_provider_chat.py --model ollama/llama3.2 --base-url http://localhost:11434
    python examples/showcases/multi_provider_chat.py --model openai/<model> --base-url http://localhost:1234/v1

The API keys are read from the environment (or a .env file), e.g. OPENAI_API_KEY.
"""

import logging

import spade
from showcase_utils import make_provider, parse_args

from spade_llm.agent import ChatAgent, LLMAgent

logging.basicConfig(level=logging.WARNING)


async def main(args):
    # The model of --model and --base-url. In code, e.g.:
    #   LLMProvider(model="openai/gpt-4o-mini")
    #   LLMProvider(model="anthropic/claude-haiku-4-5")
    #   LLMProvider(model="openai/your-local-model", base_url="http://localhost:1234/v1")
    provider = make_provider(args, temperature=0.7)

    system_prompt = "You are a helpful AI assistant. Be concise but informative."

    smart_agent = LLMAgent(
        jid="smart@localhost",
        password="smart_pass",
        provider=provider,
        system_prompt=system_prompt,
        max_interactions_per_conversation=10,
    )
    await smart_agent.start()
    print("Smart agent started: smart@localhost")

    def display_response(message: str, sender: str):
        print(f"\nAssistant: {message}")

    def on_send(message: str, recipient: str):
        print(f"You: {message}")

    chat_agent = ChatAgent(
        jid="human@localhost",
        password="human_pass",
        target_agent_jid="smart@localhost",
        display_callback=display_response,
        on_message_sent=on_send,
        verbose=False,
    )
    await chat_agent.start()
    print("Chat agent started: human@localhost")

    print("\nType 'exit' to quit.\n")

    await chat_agent.run_interactive()

    await chat_agent.stop()
    await smart_agent.stop()
    print("Agents stopped.")


if __name__ == "__main__":
    spade.run(main(parse_args()), embedded_xmpp_server=True)

"""
05 · Hooks and guardrails: control what the agent does.

Hooks run before and after each message, LLM call and tool call. A ``before_*``
hook that returns something skips the step (that is its result): here, a cache
answers repeated questions without calling the LLM, and a policy stops large
transfers. Guardrails filter what comes in and goes out.

Run it::

    python examples/05_hooks_and_guardrails.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import AgentHooks, ChatAgent, LLMAgent, tool, tool_call
from spade_llm.guardrails import KeywordGuardrail


@tool
def exchange_rate(source: str, target: str) -> float:
    """Exchange rate between two currencies (e.g. EUR, USD)."""
    return 1.08 if (source, target) == ("EUR", "USD") else 1.0


@tool
def transfer(to: str, amount: float) -> str:
    """Transfer money (in EUR) to someone."""
    return f"Transferred {amount} EUR to {to}"


class Audit(AgentHooks):
    """Logs the tool calls."""

    def before_tool(self, ctx, tool, args):
        print(f"   [audit] {ctx.conversation_id}: {tool.name}({args})")


class Cache(AgentHooks):
    """Answers the same question with the same text, without calling the LLM."""

    def __init__(self):
        self.answers = {}

    def _question(self, ctx):
        return next(m["content"] for m in reversed(ctx.history) if m["role"] == "user")

    def before_model(self, ctx, request):
        cached = self.answers.get(self._question(ctx))
        if cached:
            print("   [cache] hit")
            return {"text": cached, "tool_calls": []}

    def after_model(self, ctx, response):
        if response.get("text") and not response.get("tool_calls"):
            self.answers[self._question(ctx)] = response["text"]


class Policy(AgentHooks):
    """Transfers above 1000 EUR are not allowed: the LLM gets an error instead."""

    def before_tool(self, ctx, tool, args):
        if tool.name == "transfer" and args.get("amount", 0) > 1000:
            print("   [policy] transfer blocked")
            return {"error": "Transfers above 1000 EUR are not allowed."}


async def main():
    provider = make_provider(
        [
            tool_call("exchange_rate", source="EUR", target="USD"),
            "1 EUR is 1.08 USD today.",
            tool_call("transfer", to="Bob", amount=5000),
            "Sorry, I cannot transfer more than 1000 EUR.",
        ]
    )
    assistant = LLMAgent(
        "assistant@localhost",
        "secret",
        provider=provider,
        tools=[exchange_rate, transfer],
        hooks=[Audit(), Cache(), Policy()],
        input_guardrails=[
            KeywordGuardrail("no-secrets", ["password", "pin"], blocked_message="Please never share passwords or PINs.")
        ],
        system_prompt="You are a banking assistant.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="assistant@localhost", display_callback=quiet)
    await assistant.start()
    await user.start()

    for text in [
        "How many USD is one EUR?",
        "How many USD is one EUR?",
        "Transfer 5000 EUR to Bob",
        "My password is 1234",
    ]:
        print(f"user      > {text}")
        print(f"assistant > {await user.ask(text)}")

    print(f"\nLLM calls: {assistant.get_usage().llm_calls} (the cached answer did not need one)")
    await user.stop()
    await assistant.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

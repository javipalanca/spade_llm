"""Hooks around messages, LLM calls and tool calls, and tools that receive a ToolContext."""

from typing import List
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm import AgentHooks, ScriptedProvider, ToolContext, tool, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.guardrails import KeywordGuardrail
from spade_llm.guardrails.base import GuardrailAction


def make_message(body: str, thread: str = "conv") -> Message:
    msg = Message(to="llm@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


async def process(behaviour: LLMBehaviour, *bodies: str, thread: str = "conv") -> List[str]:
    for body in bodies:
        behaviour.receive = AsyncMock(return_value=make_message(body, thread))
        await behaviour.run()
    await behaviour.wait_pending()
    return [call.args[0].body for call in behaviour.send.call_args_list]


def make_behaviour(provider, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.send = AsyncMock()
    return behaviour


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


class Recorder(AgentHooks):
    def __init__(self):
        self.events = []

    def before_agent(self, ctx):
        self.events.append(("before_agent", ctx.message.body))

    async def after_agent(self, ctx, response):
        self.events.append(("after_agent", response))

    def before_model(self, ctx, request):
        self.events.append(("before_model", request.iteration, [t.name for t in request.tools]))

    def after_model(self, ctx, response):
        self.events.append(("after_model", response.get("text"), len(response.get("tool_calls") or [])))

    def before_tool(self, ctx, tool, args):
        self.events.append(("before_tool", tool.name, dict(args), ctx.tool_call_id))

    def after_tool(self, ctx, tool, args, result):
        self.events.append(("after_tool", tool.name, result))


class TestHookOrder:
    @pytest.mark.asyncio
    async def test_hooks_are_called_around_each_step(self):
        recorder = Recorder()
        provider = ScriptedProvider([tool_call("add", call_id="c1", a=2, b=3), "The sum is 5"])
        behaviour = make_behaviour(provider, tools=[add], hooks=[recorder])

        assert await process(behaviour, "2+3?") == ["The sum is 5"]
        assert recorder.events == [
            ("before_agent", "2+3?"),
            ("before_model", 1, ["add"]),
            ("after_model", None, 1),
            ("before_tool", "add", {"a": 2, "b": 3}, "c1"),
            ("after_tool", "add", 5),
            ("before_model", 2, ["add"]),
            ("after_model", "The sum is 5", 0),
            ("after_agent", "The sum is 5"),
        ]


class TestShortCircuits:
    @pytest.mark.asyncio
    async def test_before_agent_answers_without_the_llm(self):
        class Cache(AgentHooks):
            def before_agent(self, ctx):
                if ctx.message.body == "ping":
                    return "pong"

        provider = ScriptedProvider(["from the LLM"])
        behaviour = make_behaviour(provider, hooks=[Cache()])

        assert await process(behaviour, "ping", "other") == ["pong", "from the LLM"]
        assert len(provider.calls) == 1
        # The short-circuited answer is in the history
        history = behaviour.context.get_conversation_history("conv")
        assert [m["content"] for m in history] == ["ping", "pong", "other", "from the LLM"]

    @pytest.mark.asyncio
    async def test_before_model_replaces_the_llm_call(self):
        class Mock(AgentHooks):
            async def before_model(self, ctx, request):
                return {"text": "mocked", "tool_calls": [], "structured": None}

        provider = ScriptedProvider(["real"])
        behaviour = make_behaviour(provider, hooks=[Mock()])

        assert await process(behaviour, "hi") == ["mocked"]
        assert provider.calls == []

    @pytest.mark.asyncio
    async def test_before_model_can_change_the_request(self):
        class NoTools(AgentHooks):
            def before_model(self, ctx, request):
                request.tools.clear()

        provider = ScriptedProvider(["ok"])
        behaviour = make_behaviour(provider, tools=[add], hooks=[NoTools()])

        await process(behaviour, "hi")
        assert provider.calls[0]["tools"] == []

    @pytest.mark.asyncio
    async def test_before_tool_skips_the_tool(self):
        class Deny(AgentHooks):
            def before_tool(self, ctx, tool, args):
                return {"error": f"{tool.name} is not allowed"}

        calls = []

        @tool
        def dangerous() -> str:
            calls.append(1)
            return "done"

        provider = ScriptedProvider([tool_call("dangerous"), "ok"])
        behaviour = make_behaviour(provider, tools=[dangerous], hooks=[Deny()])

        await process(behaviour, "do it")
        assert calls == []
        tool_message = provider.calls[1]["messages"][-1]
        assert tool_message["role"] == "tool"
        assert tool_message["content"] == '{"error": "dangerous is not allowed"}'

    @pytest.mark.asyncio
    async def test_before_tool_can_change_the_arguments(self):
        class Double(AgentHooks):
            def before_tool(self, ctx, tool, args):
                args["a"] *= 2

        provider = ScriptedProvider([tool_call("add", a=1, b=1), "ok"])
        behaviour = make_behaviour(provider, tools=[add], hooks=[Double()])

        await process(behaviour, "1+1")
        assert provider.calls[1]["messages"][-1]["content"] == "3"


class TestReplacements:
    @pytest.mark.asyncio
    async def test_after_hooks_chain(self):
        class Upper(AgentHooks):
            def after_agent(self, ctx, response):
                return response.upper()

        class Exclaim(AgentHooks):
            def after_agent(self, ctx, response):
                return response + "!"

        behaviour = make_behaviour(ScriptedProvider(["hello"]), hooks=[Upper(), Exclaim()])

        assert await process(behaviour, "hi") == ["HELLO!"]
        # The context keeps what was sent
        assert behaviour.context.get_conversation_history("conv")[-1]["content"] == "HELLO!"

    @pytest.mark.asyncio
    async def test_after_model_replaces_the_response(self):
        class Rewrite(AgentHooks):
            def after_model(self, ctx, response):
                if response.get("text"):
                    return {**response, "text": "rewritten"}

        behaviour = make_behaviour(ScriptedProvider(["original"]), hooks=[Rewrite()])
        assert await process(behaviour, "hi") == ["rewritten"]

    @pytest.mark.asyncio
    async def test_after_tool_replaces_the_result(self):
        class Redact(AgentHooks):
            def after_tool(self, ctx, tool, args, result):
                return "[redacted]"

        provider = ScriptedProvider([tool_call("add", a=1, b=1), "ok"])
        behaviour = make_behaviour(provider, tools=[add], hooks=[Redact()])

        await process(behaviour, "1+1")
        assert provider.calls[1]["messages"][-1]["content"] == "[redacted]"

    @pytest.mark.asyncio
    async def test_after_tool_sees_errors(self):
        seen = []

        class Watch(AgentHooks):
            def after_tool(self, ctx, tool, args, result):
                seen.append(result)

        @tool
        def broken() -> str:
            raise RuntimeError("boom")

        provider = ScriptedProvider([tool_call("broken"), "ok"])
        behaviour = make_behaviour(provider, tools=[broken], hooks=[Watch()])

        await process(behaviour, "go")
        assert seen == [{"error": "Error executing tool broken: boom"}]

    @pytest.mark.asyncio
    async def test_output_guardrails_run_after_after_agent(self):
        class Leak(AgentHooks):
            def after_agent(self, ctx, response):
                return response + " secret"

        guardrail = KeywordGuardrail("no-secrets", ["secret"], action=GuardrailAction.MODIFY, replacement="***")
        behaviour = make_behaviour(ScriptedProvider(["hello"]), hooks=[Leak()], output_guardrails=[guardrail])
        assert await process(behaviour, "hi") == ["hello ***"]


class TestState:
    @pytest.mark.asyncio
    async def test_state_is_per_conversation_and_shared_by_hooks_and_tools(self):
        class Count(AgentHooks):
            def before_agent(self, ctx):
                ctx.state["messages"] = ctx.state.get("messages", 0) + 1

        @tool
        def how_many(ctx: ToolContext) -> int:
            """Messages in this conversation."""
            return ctx.state["messages"]

        provider = ScriptedProvider([tool_call("how_many"), "ok"] * 3)
        behaviour = make_behaviour(provider, tools=[how_many], hooks=[Count()])

        await process(behaviour, "one", thread="a")
        await process(behaviour, "two", thread="a")
        await process(behaviour, "three", thread="b")

        results = [call["messages"][-1]["content"] for call in provider.calls if call["messages"][-1]["role"] == "tool"]
        assert results == ["1", "2", "1"]
        assert behaviour.get_conversation_data("a") == {"messages": 2}
        assert behaviour.get_conversation_data("b") == {"messages": 1}

    @pytest.mark.asyncio
    async def test_tool_context_has_the_message_and_agent(self):
        seen = {}

        @tool
        def inspect_ctx(ctx: ToolContext) -> str:
            seen.update(
                conversation=ctx.conversation_id,
                body=ctx.message.body,
                tool=ctx.tool_name,
                call=ctx.tool_call_id,
                behaviour=ctx.behaviour,
                history=len(ctx.history),
            )
            return "ok"

        provider = ScriptedProvider([tool_call("inspect_ctx", call_id="call-9"), "done"])
        behaviour = make_behaviour(provider, tools=[inspect_ctx])

        await process(behaviour, "look", thread="t1")
        assert seen == {
            "conversation": "t1",
            "body": "look",
            "tool": "inspect_ctx",
            "call": "call-9",
            "behaviour": behaviour,
            "history": 2,  # the user message and the assistant tool call
        }


class TestScriptedProvider:
    @pytest.mark.asyncio
    async def test_default_and_callable_responses(self):
        provider = ScriptedProvider(["first"], default=lambda messages, tools: f"echo {messages[-1]['content']}")
        behaviour = make_behaviour(provider)

        assert await process(behaviour, "a", "b") == ["first", "echo b"]

    @pytest.mark.asyncio
    async def test_structured_output(self):
        from pydantic import BaseModel

        class Answer(BaseModel):
            value: int

        provider = ScriptedProvider(['{"value": 42}'])
        behaviour = make_behaviour(provider, output_schema=Answer)

        assert await process(behaviour, "?") == ['{"value":42}']

"""Concurrency of LLMBehaviour: conversations in parallel, messages of one conversation in order,
parallel tool calls and the full assistant message kept in the context."""

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm.behaviour import LLMBehaviour
from spade_llm.context import ContextManager
from spade_llm.providers.base_provider import BaseLLMProvider
from spade_llm.tools import LLMTool
from spade_llm.utils import get_current_conversation_id


def make_message(body: str, thread: str) -> Message:
    msg = Message(to="llm@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


class GatedProvider(BaseLLMProvider):
    """Answers each message with its own text, after waiting for the gate of its conversation."""

    def __init__(self):
        self.gates: Dict[str, asyncio.Event] = {}
        self.started: List[str] = []
        self.prompts: List[List[Dict[str, Any]]] = []

    async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
        prompt = context.get_prompt(conversation_id)
        self.prompts.append(prompt)
        last_user = [m["content"] for m in prompt if m["role"] == "user"][-1]
        self.started.append(last_user)
        gate = self.gates.get(last_user)
        if gate is not None:
            await gate.wait()
        return {"text": f"answer to {last_user}", "tool_calls": [], "structured": None}


def make_behaviour(provider, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.send = AsyncMock()
    return behaviour


async def feed(behaviour: LLMBehaviour, *messages: Message) -> None:
    for msg in messages:
        behaviour.receive = AsyncMock(return_value=msg)
        await behaviour.run()


def sent_bodies(behaviour: LLMBehaviour) -> List[str]:
    return [call.args[0].body for call in behaviour.send.call_args_list]


class TestConcurrentConversations:
    @pytest.mark.asyncio
    async def test_slow_conversation_does_not_block_others(self):
        provider = GatedProvider()
        provider.gates["slow"] = asyncio.Event()
        behaviour = make_behaviour(provider)

        await feed(behaviour, make_message("slow", "conv-a"), make_message("fast", "conv-b"))

        # run() returned for both messages; the fast conversation is answered
        # while the slow one is still waiting for its LLM call
        for _ in range(50):
            if sent_bodies(behaviour):
                break
            await asyncio.sleep(0.01)
        assert sent_bodies(behaviour) == ["answer to fast"]

        provider.gates["slow"].set()
        await behaviour.wait_pending()
        assert sent_bodies(behaviour) == ["answer to fast", "answer to slow"]

    @pytest.mark.asyncio
    async def test_messages_of_one_conversation_are_processed_in_order(self):
        provider = GatedProvider()
        provider.gates["first"] = asyncio.Event()
        behaviour = make_behaviour(provider)

        await feed(behaviour, make_message("first", "conv"), make_message("second", "conv"))
        await asyncio.sleep(0.05)
        # The second message waits for the first one of the same conversation
        assert provider.started == ["first"]

        provider.gates["first"].set()
        await behaviour.wait_pending()

        assert sent_bodies(behaviour) == ["answer to first", "answer to second"]
        # The second LLM call sees the first exchange in its history
        second_prompt = provider.prompts[1]
        assert [m["content"] for m in second_prompt] == ["first", "answer to first", "second"]
        # The per-conversation lock is released and forgotten
        assert not behaviour.conversations.has_busy()

    @pytest.mark.asyncio
    async def test_serial_mode_waits_for_each_message(self):
        provider = GatedProvider()
        behaviour = make_behaviour(provider, concurrent_conversations=False)

        await feed(behaviour, make_message("hello", "conv"))

        # No background task: the answer is sent when run() returns
        assert sent_bodies(behaviour) == ["answer to hello"]
        assert not behaviour._pending_tasks

    @pytest.mark.asyncio
    async def test_on_end_cancels_messages_in_progress(self):
        provider = GatedProvider()
        provider.gates["never"] = asyncio.Event()
        behaviour = make_behaviour(provider)

        await feed(behaviour, make_message("never", "conv"))
        await asyncio.sleep(0.01)
        assert len(behaviour._pending_tasks) == 1

        await behaviour.on_end()

        assert not behaviour._pending_tasks
        behaviour.send.assert_not_called()

    @pytest.mark.asyncio
    async def test_error_reply_does_not_leak_internal_details(self):
        class FailingProvider(BaseLLMProvider):
            async def get_llm_response(self, *args, **kwargs):
                raise RuntimeError("secret connection string")

        behaviour = make_behaviour(FailingProvider())
        await feed(behaviour, make_message("hi", "conv"))
        await behaviour.wait_pending()

        body = sent_bodies(behaviour)[0]
        assert body.startswith("Error processing your message")
        assert "RuntimeError" in body
        assert "secret" not in body

    @pytest.mark.asyncio
    async def test_metadata_of_the_message_reaches_the_routing_function(self):
        seen = {}

        def routing(msg, response, context):
            seen["metadata"] = dict(msg.metadata)
            return "other@localhost"

        behaviour = make_behaviour(GatedProvider(), routing_function=routing)
        msg = make_message("hi", "conv")
        msg.set_metadata("priority", "high")
        await feed(behaviour, msg)
        await behaviour.wait_pending()

        assert seen["metadata"]["priority"] == "high"


class ToolCallingProvider(BaseLLMProvider):
    """First call: asks for the given tool calls. Second call: final answer."""

    def __init__(self, tool_calls: List[Dict[str, Any]], assistant_message: Optional[Dict[str, Any]] = None):
        self.tool_calls = tool_calls
        self.assistant_message = assistant_message
        self.calls = 0
        self.prompts = []

    async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
        self.calls += 1
        self.prompts.append(context.get_prompt(conversation_id))
        if self.calls == 1:
            response = {"text": None, "tool_calls": self.tool_calls, "structured": None}
            if self.assistant_message is not None:
                response["assistant_message"] = self.assistant_message
            return response
        return {"text": "done", "tool_calls": [], "structured": None}


def tool_result_contents(prompt) -> List[str]:
    return [m["content"] for m in prompt if m["role"] == "tool"]


class TestParallelToolCalls:
    def make_tools(self, concurrency: Dict[str, int]):
        async def slow(name: str) -> str:
            concurrency["now"] += 1
            concurrency["max"] = max(concurrency["max"], concurrency["now"])
            await asyncio.sleep(0.05)
            concurrency["now"] -= 1
            return f"result {name}"

        return [
            LLMTool(
                name="slow",
                description="slow tool",
                parameters={"type": "object", "properties": {"name": {"type": "string"}}},
                func=slow,
            )
        ]

    def calls(self, n: int):
        return [{"id": f"call_{i}", "name": "slow", "arguments": {"name": str(i)}} for i in range(n)]

    @pytest.mark.asyncio
    async def test_tool_calls_run_concurrently_and_results_keep_their_order(self):
        concurrency = {"now": 0, "max": 0}
        provider = ToolCallingProvider(self.calls(3))
        behaviour = make_behaviour(provider, tools=self.make_tools(concurrency))

        await feed(behaviour, make_message("go", "conv"))
        await behaviour.wait_pending()

        assert concurrency["max"] == 3
        assert tool_result_contents(provider.prompts[1]) == ["result 0", "result 1", "result 2"]
        assert sent_bodies(behaviour) == ["done"]

    @pytest.mark.asyncio
    async def test_tool_calls_run_one_by_one_when_disabled(self):
        concurrency = {"now": 0, "max": 0}
        provider = ToolCallingProvider(self.calls(3))
        behaviour = make_behaviour(provider, tools=self.make_tools(concurrency), parallel_tool_calls=False)

        await feed(behaviour, make_message("go", "conv"))
        await behaviour.wait_pending()

        assert concurrency["max"] == 1
        assert tool_result_contents(provider.prompts[1]) == ["result 0", "result 1", "result 2"]

    @pytest.mark.asyncio
    async def test_tools_see_their_own_conversation(self):
        seen = []

        async def whoami() -> str:
            await asyncio.sleep(0.02)
            seen.append(get_current_conversation_id())
            return "ok"

        tool = LLMTool(name="whoami", description="", parameters={"type": "object", "properties": {}}, func=whoami)
        provider = ToolCallingProvider([{"id": "c1", "name": "whoami", "arguments": {}}])
        provider_b = ToolCallingProvider([{"id": "c1", "name": "whoami", "arguments": {}}])

        class PerConversation(BaseLLMProvider):
            async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
                target = provider if conversation_id == "conv-a" else provider_b
                return await target.get_llm_response(context, tools, conversation_id, output_schema)

        behaviour = make_behaviour(PerConversation(), tools=[tool])
        await feed(behaviour, make_message("a", "conv-a"), make_message("b", "conv-b"))
        await behaviour.wait_pending()

        assert sorted(seen) == ["conv-a", "conv-b"]
        assert get_current_conversation_id() is None

    @pytest.mark.asyncio
    async def test_max_tool_iterations_is_configurable(self):
        class AlwaysTools(BaseLLMProvider):
            def __init__(self):
                self.calls = 0

            async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
                self.calls += 1
                if tools:
                    return {"text": None, "tool_calls": [{"id": f"c{self.calls}", "name": "slow", "arguments": {}}]}
                return {"text": "forced", "tool_calls": []}

        provider = AlwaysTools()
        tools = self.make_tools({"now": 0, "max": 0})
        behaviour = make_behaviour(provider, tools=tools, max_tool_iterations=2)
        await feed(behaviour, make_message("go", "conv"))
        await behaviour.wait_pending()

        # 2 iterations with tools + 1 forced final answer
        assert provider.calls == 3
        assert sent_bodies(behaviour) == ["forced"]


class TestAssistantMessageKept:
    @pytest.mark.asyncio
    async def test_provider_assistant_message_is_sent_back_to_the_model(self):
        """Regression for issue #20: Gemini rejects tool calls without their thought signature."""
        tool_call = {"id": "call_1", "name": "slow", "arguments": {"name": "x"}}
        assistant_message = {
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "slow", "arguments": '{"name": "x"}'},
                    "provider_specific_fields": {"thought_signature": "c2lnbmF0dXJl"},
                }
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "...", "signature": "abc"}],
        }
        provider = ToolCallingProvider([tool_call], assistant_message)
        behaviour = make_behaviour(provider, tools=TestParallelToolCalls().make_tools({"now": 0, "max": 0}))

        await feed(behaviour, make_message("go", "conv"))
        await behaviour.wait_pending()

        sent_back = next(m for m in provider.prompts[1] if m["role"] == "assistant")
        assert sent_back["content"] == "Let me check."
        assert sent_back["tool_calls"][0]["provider_specific_fields"] == {"thought_signature": "c2lnbmF0dXJl"}
        assert sent_back["thinking_blocks"] == assistant_message["thinking_blocks"]

    @pytest.mark.asyncio
    async def test_providers_without_assistant_message_still_work(self):
        provider = ToolCallingProvider([{"id": "call_1", "name": "slow", "arguments": {"name": "x"}}])
        behaviour = make_behaviour(provider, tools=TestParallelToolCalls().make_tools({"now": 0, "max": 0}))

        await feed(behaviour, make_message("go", "conv"))
        await behaviour.wait_pending()

        sent_back = next(m for m in provider.prompts[1] if m["role"] == "assistant")
        assert sent_back["tool_calls"][0]["function"]["name"] == "slow"
        assert sent_bodies(behaviour) == ["done"]

    def test_context_keeps_provider_fields_only_for_assistant_messages(self):
        context = ContextManager()
        context.add_message_dict(
            {"role": "assistant", "content": None, "tool_calls": [], "provider_specific_fields": {"a": 1}}, "c"
        )
        context.add_message_dict({"role": "user", "content": "hi", "provider_specific_fields": {"a": 1}}, "c")
        prompt = context.get_prompt("c")
        assert prompt[0]["provider_specific_fields"] == {"a": 1}
        assert "provider_specific_fields" not in prompt[1]

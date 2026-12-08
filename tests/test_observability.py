"""Usage accounting and OpenTelemetry tracing (GenAI conventions, context in XMPP metadata)."""

from typing import List
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm import ScriptedProvider, tool, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.providers import LLMProvider
from spade_llm.usage import Usage

otel_trace = pytest.importorskip("opentelemetry.trace")
sdk_trace = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def make_message(body: str, thread: str = "conv", **metadata) -> Message:
    msg = Message(to="llm@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    for key, value in metadata.items():
        msg.set_metadata(key, value)
    return msg


async def process(behaviour: LLMBehaviour, *messages: Message) -> List[Message]:
    for msg in messages:
        behaviour.receive = AsyncMock(return_value=msg)
        await behaviour.run()
    await behaviour.wait_pending()
    return [call.args[0] for call in behaviour.send.call_args_list]


def make_behaviour(provider, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.send = AsyncMock()
    return behaviour


@pytest.fixture
def spans(monkeypatch):
    """Spans finished during the test."""
    exporter = InMemorySpanExporter()
    provider = sdk_trace.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", provider.get_tracer)
    yield exporter
    provider.shutdown()


def scripted_with_usage():
    return ScriptedProvider(
        [
            {
                "tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 2, "b": 3}}],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                "cost": 0.001,
                "response_model": "scripted-1",
                "finish_reason": "tool_calls",
            },
            {
                "text": "5",
                "usage": {"input_tokens": 20, "output_tokens": 1, "total_tokens": 21},
                "cost": 0.002,
                "finish_reason": "stop",
            },
        ]
    )


class TestUsage:
    @pytest.mark.asyncio
    async def test_usage_per_conversation_and_total(self):
        provider = scripted_with_usage()
        provider.add_responses({"text": "hi", "usage": {"input_tokens": 3, "output_tokens": 1}, "cost": None})
        behaviour = make_behaviour(provider, tools=[add])

        # One after the other: concurrent conversations would take the scripted answers in any order
        await process(behaviour, make_message("2+3", thread="a"))
        await process(behaviour, make_message("hello", thread="b"))

        assert behaviour.get_usage("a") == Usage(
            llm_calls=2, input_tokens=30, output_tokens=6, total_tokens=36, cost=pytest.approx(0.003)
        )
        assert behaviour.get_usage("b") == Usage(llm_calls=1, input_tokens=3, output_tokens=1, total_tokens=4)
        assert behaviour.get_usage() == Usage(
            llm_calls=3, input_tokens=33, output_tokens=7, total_tokens=40, cost=pytest.approx(0.003)
        )
        assert behaviour.get_usage("unknown") == Usage()

    @pytest.mark.asyncio
    async def test_llm_provider_reports_usage_and_cost(self):
        from spade_llm.context import ContextManager

        context = ContextManager()
        context.add_message(make_message("Hello"), "conv")
        provider = LLMProvider(model="openai/gpt-4o-mini", mock_response="Hi there")

        response = await provider.get_llm_response(context, conversation_id="conv")

        assert response["text"] == "Hi there"
        assert response["usage"]["input_tokens"] > 0
        assert response["usage"]["output_tokens"] > 0
        assert (
            response["usage"]["total_tokens"] == response["usage"]["input_tokens"] + response["usage"]["output_tokens"]
        )
        assert response["cost"] is None or response["cost"] >= 0
        assert response["finish_reason"] == "stop"

    @pytest.mark.asyncio
    async def test_unknown_model_of_an_openai_compatible_server_prints_nothing(self, capsys):
        """A server that returns a model name without a provider prefix ("qwen4")
        must not make LiteLLM print its "Provider List" banner on every call."""
        from spade_llm.context import ContextManager

        context = ContextManager()
        context.add_message(make_message("Hello"), "conv")
        provider = LLMProvider(model="openai/qwen4", mock_response="Hi there")

        response = await provider.get_llm_response(context, conversation_id="conv")

        assert response["text"] == "Hi there"
        assert response["cost"] is None
        assert "Provider List" not in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_known_model_still_reports_its_cost(self):
        from spade_llm.context import ContextManager

        context = ContextManager()
        context.add_message(make_message("Hello"), "conv")
        provider = LLMProvider(model="openai/gpt-4o-mini", mock_response="Hi there")

        response = await provider.get_llm_response(context, conversation_id="conv")

        assert response["cost"] > 0


class TestSpans:
    @pytest.mark.asyncio
    async def test_spans_for_a_message_with_a_tool_call(self, spans):
        behaviour = make_behaviour(scripted_with_usage(), tools=[add])

        await process(behaviour, make_message("2+3", thread="conv-1"))

        finished = {span.name: span for span in spans.get_finished_spans()}
        assert set(finished) == {"invoke_agent", "chat scripted", "execute_tool add"}
        root = finished["invoke_agent"]
        assert root.kind == otel_trace.SpanKind.SERVER
        assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
        assert root.attributes["gen_ai.conversation.id"] == "conv-1"

        chats = [s for s in spans.get_finished_spans() if s.name == "chat scripted"]
        assert len(chats) == 2
        first = chats[0]
        assert first.kind == otel_trace.SpanKind.CLIENT
        assert first.attributes["gen_ai.operation.name"] == "chat"
        assert first.attributes["gen_ai.request.model"] == "scripted"
        assert first.attributes["gen_ai.response.model"] == "scripted-1"
        assert first.attributes["gen_ai.usage.input_tokens"] == 10
        assert first.attributes["gen_ai.usage.output_tokens"] == 5
        assert tuple(first.attributes["gen_ai.response.finish_reasons"]) == ("tool_calls",)

        tool_span = finished["execute_tool add"]
        assert tool_span.attributes["gen_ai.tool.name"] == "add"
        assert tool_span.attributes["gen_ai.tool.call.id"] == "c1"

        # All the spans belong to the same trace, under the invoke_agent span
        for span in spans.get_finished_spans():
            assert span.context.trace_id == root.context.trace_id
            if span is not root:
                assert span.parent.span_id == root.context.span_id

    @pytest.mark.asyncio
    async def test_failed_tool_marks_its_span(self, spans):
        @tool
        def broken() -> str:
            raise RuntimeError("boom")

        behaviour = make_behaviour(ScriptedProvider([tool_call("broken"), "ok"]), tools=[broken])
        await process(behaviour, make_message("go"))

        tool_span = next(s for s in spans.get_finished_spans() if s.name == "execute_tool broken")
        assert tool_span.status.status_code == otel_trace.StatusCode.ERROR
        assert tool_span.attributes["error.type"] == "RuntimeError"

    @pytest.mark.asyncio
    async def test_trace_continues_across_agents(self, spans):
        """The trace context travels in the message metadata (W3C traceparent)."""
        trace_id = "0af7651916cd43dd8448eb211c80319c"
        parent_span_id = "b7ad6b7169203331"
        incoming = make_message("hi", traceparent=f"00-{trace_id}-{parent_span_id}-01")
        behaviour = make_behaviour(ScriptedProvider(["hello"]))

        replies = await process(behaviour, incoming)

        root = next(s for s in spans.get_finished_spans() if s.name == "invoke_agent")
        assert format(root.context.trace_id, "032x") == trace_id
        assert format(root.parent.span_id, "016x") == parent_span_id

        # The reply carries the trace to the next agent, with the agent span as parent
        traceparent = replies[0].get_metadata("traceparent")
        assert traceparent.split("-")[1] == trace_id
        assert traceparent.split("-")[2] == format(root.context.span_id, "016x")

    @pytest.mark.asyncio
    async def test_no_trace_metadata_starts_a_new_trace(self, spans):
        behaviour = make_behaviour(ScriptedProvider(["hello"]))
        await process(behaviour, make_message("hi"))

        root = next(s for s in spans.get_finished_spans() if s.name == "invoke_agent")
        assert root.parent is None

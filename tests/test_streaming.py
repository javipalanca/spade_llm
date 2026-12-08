"""Streaming of the text of the answers while the LLM generates it."""

from typing import List
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel
from spade.message import Message

from spade_llm import ScriptedProvider, tool, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.context import ContextManager
from spade_llm.guardrails import KeywordGuardrail
from spade_llm.providers import LLMProvider
from spade_llm.providers.base_provider import BaseLLMProvider


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def make_message(body: str, thread: str = "conv") -> Message:
    msg = Message(to="llm@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


async def process(behaviour: LLMBehaviour, *messages: Message) -> List[Message]:
    for msg in messages:
        behaviour.receive = AsyncMock(return_value=msg)
        await behaviour.run()
    await behaviour.wait_pending()
    return [call.args[0] for call in behaviour.send.call_args_list]


def make_behaviour(provider, **kwargs) -> LLMBehaviour:
    kwargs.setdefault("stream", True)
    kwargs.setdefault("stream_interval", 0)
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.send = AsyncMock()
    return behaviour


def chunks_of(sent: List[Message]) -> List[Message]:
    return [m for m in sent if m.get_metadata("message_type") == "llm_stream"]


def answers_of(sent: List[Message]) -> List[Message]:
    return [m for m in sent if m.get_metadata("message_type") == "llm"]


class TestBehaviourStreaming:
    @pytest.mark.asyncio
    async def test_text_is_sent_while_generated(self):
        behaviour = make_behaviour(ScriptedProvider(["The answer is 42"]))

        sent = await process(behaviour, make_message("question"))

        chunks = chunks_of(sent)
        (answer,) = answers_of(sent)
        assert [c.body for c in chunks] == ["The ", "answer ", "is ", "42"]
        assert [c.get_metadata("seq") for c in chunks] == ["0", "1", "2", "3"]
        assert {c.get_metadata("stream_id") for c in chunks} == {answer.get_metadata("stream_id")}
        assert all(str(c.to) == "user@localhost" and c.thread == "conv" for c in chunks)
        assert answer.body == "The answer is 42"
        assert sent[-1] is answer  # the answer closes the stream

    @pytest.mark.asyncio
    async def test_text_is_grouped_by_interval(self):
        behaviour = make_behaviour(ScriptedProvider(["The answer is 42"]), stream_interval=60)

        sent = await process(behaviour, make_message("question"))

        assert [c.body for c in chunks_of(sent)] == ["The answer is 42"]

    @pytest.mark.asyncio
    async def test_tool_calls_are_not_streamed(self):
        behaviour = make_behaviour(ScriptedProvider([tool_call("add", a=1, b=2), "It is 3"]), tools=[add])

        sent = await process(behaviour, make_message("1+2?"))

        assert "".join(c.body for c in chunks_of(sent)) == "It is 3"
        assert answers_of(sent)[0].body == "It is 3"

    @pytest.mark.asyncio
    async def test_each_answer_has_its_own_stream(self):
        behaviour = make_behaviour(ScriptedProvider(["one", "two"]))

        sent = await process(behaviour, make_message("a"), make_message("b"))

        answers = answers_of(sent)
        ids = [a.get_metadata("stream_id") for a in answers]
        assert len(set(ids)) == 2
        assert [c.get_metadata("seq") for c in chunks_of(sent)] == ["0", "0"]
        assert behaviour._stream_ids == {} and behaviour._stream_seqs == {}

    @pytest.mark.asyncio
    async def test_chunks_go_to_reply_to(self):
        behaviour = make_behaviour(ScriptedProvider(["hello"]), reply_to="other@localhost")

        sent = await process(behaviour, make_message("hi"))

        assert {str(m.to) for m in sent} == {"other@localhost"}

    @pytest.mark.asyncio
    async def test_not_streamed_by_default(self):
        behaviour = make_behaviour(ScriptedProvider(["hello there"]), stream=False)

        sent = await process(behaviour, make_message("hi"))

        assert chunks_of(sent) == []
        assert answers_of(sent)[0].get_metadata("stream_id") is None

    @pytest.mark.asyncio
    async def test_not_streamed_with_output_guardrails(self, caplog):
        guardrail = KeywordGuardrail("no-secrets", blocked_keywords=["secret"])
        behaviour = make_behaviour(ScriptedProvider(["the secret is 42"]), output_guardrails=[guardrail])
        assert "Streaming is disabled" in caplog.text

        sent = await process(behaviour, make_message("tell me"))

        assert chunks_of(sent) == []
        assert "secret" not in answers_of(sent)[0].body

    @pytest.mark.asyncio
    async def test_not_streamed_with_structured_output(self):
        class Answer(BaseModel):
            value: int

        behaviour = make_behaviour(ScriptedProvider([Answer(value=42)]), output_schema=Answer)

        sent = await process(behaviour, make_message("question"))

        assert chunks_of(sent) == []
        assert answers_of(sent)[0].body == '{"value":42}'

    @pytest.mark.asyncio
    async def test_not_streamed_with_routing_function(self):
        behaviour = make_behaviour(ScriptedProvider(["hello there"]), routing_function=lambda m, r, c: "x@localhost")

        sent = await process(behaviour, make_message("hi"))

        assert chunks_of(sent) == []

    @pytest.mark.asyncio
    async def test_provider_without_streaming(self):
        class Plain(BaseLLMProvider):
            async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
                return {"text": "plain answer", "tool_calls": [], "structured": None}

        behaviour = make_behaviour(Plain())

        sent = await process(behaviour, make_message("hi"))

        assert chunks_of(sent) == []
        assert answers_of(sent)[0].body == "plain answer"

    @pytest.mark.asyncio
    async def test_lost_chunks_do_not_stop_the_answer(self):
        behaviour = make_behaviour(ScriptedProvider(["hello there"]))

        async def send(msg):
            if msg.get_metadata("message_type") == "llm_stream":
                raise ConnectionError("down")

        behaviour.send = AsyncMock(side_effect=send)

        sent = await process(behaviour, make_message("hi"))

        assert answers_of(sent)[0].body == "hello there"


class TestProviderStreaming:
    @pytest.mark.asyncio
    async def test_llm_provider_streams_text(self):
        context = ContextManager()
        context.add_message(make_message("Hello"), "conv")
        provider = LLMProvider(model="openai/gpt-4o-mini", mock_response="Hi there, how are you?")
        pieces = []

        response = await provider.stream_llm_response(context, conversation_id="conv", on_text=pieces.append)

        assert len(pieces) > 1
        assert "".join(pieces) == "Hi there, how are you?"
        assert response["text"] == "Hi there, how are you?"
        assert response["tool_calls"] == []
        assert response["usage"]["output_tokens"] > 0
        assert response["finish_reason"] == "stop"

    @pytest.mark.asyncio
    async def test_llm_provider_async_callback(self):
        context = ContextManager()
        context.add_message(make_message("Hello"), "conv")
        provider = LLMProvider(model="openai/gpt-4o-mini", mock_response="Hi there")
        pieces = []

        async def on_text(text):
            pieces.append(text)

        await provider.stream_llm_response(context, conversation_id="conv", on_text=on_text)

        assert "".join(pieces) == "Hi there"

    @pytest.mark.asyncio
    async def test_default_stream_gives_the_whole_text(self):
        class Plain(BaseLLMProvider):
            async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
                return {"text": "all at once", "tool_calls": [], "structured": None}

        pieces = []
        response = await Plain().stream_llm_response(ContextManager(), on_text=pieces.append)

        assert pieces == ["all at once"]
        assert response["text"] == "all at once"
        assert Plain.supports_streaming is False

"""Requests to other agents: replies matched by thread and sender, without polling."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm import AgentTool, ScriptedProvider, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.multiagent import (
    HANDOFF_FROM,
    ReplyTemplate,
    RequestTracker,
    request_thread,
    send_request,
)


def reply(sender: str, body: str, thread: str, **metadata) -> Message:
    msg = Message(to="me@localhost", sender=sender, body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    for key, value in metadata.items():
        msg.set_metadata(key, value)
    return msg


class TestRequestThread:
    def test_a_conversation_has_one_thread_per_agent(self):
        assert request_thread("conv", "Writer@localhost/res") == "conv:writer@localhost"
        assert request_thread("conv", "writer@localhost") == request_thread("conv", "writer@localhost")

    def test_without_a_conversation_each_request_has_its_own_thread(self):
        first, second = request_thread(None, "a@localhost"), request_thread(None, "a@localhost")
        assert first.startswith("request-") and first != second


class TestRequestTracker:
    @pytest.mark.asyncio
    async def test_a_reply_resolves_its_request(self):
        tracker = RequestTracker()
        future = tracker.expect("t1", "agent@localhost")

        assert tracker.resolve(reply("agent@localhost/r1", "done", "t1"))
        assert future.result().body == "done"
        assert tracker.pending_count() == 0

    @pytest.mark.asyncio
    async def test_messages_of_other_threads_or_senders_are_not_replies(self):
        tracker = RequestTracker()
        tracker.expect("t1", "agent@localhost")

        assert not tracker.resolve(reply("other@localhost", "x", "t1"))
        assert not tracker.resolve(reply("agent@localhost", "x", "t2"))
        assert not tracker.is_reply(reply("agent@localhost", "x", ""))
        assert tracker.pending_count() == 1

    @pytest.mark.asyncio
    async def test_stream_messages_are_not_replies(self):
        tracker = RequestTracker()
        tracker.expect("t1", "agent@localhost")

        assert not tracker.is_reply(reply("agent@localhost", "par", "t1", message_type="llm_stream"))

    @pytest.mark.asyncio
    async def test_replies_of_a_thread_are_matched_in_order(self):
        tracker = RequestTracker()
        first, second = tracker.expect("t", "a@localhost"), tracker.expect("t", "a@localhost")

        tracker.resolve(reply("a@localhost", "1", "t"))
        tracker.resolve(reply("a@localhost", "2", "t"))

        assert (first.result().body, second.result().body) == ("1", "2")

    @pytest.mark.asyncio
    async def test_late_replies_are_recognised_and_dropped(self):
        tracker = RequestTracker()
        future = tracker.expect("t", "a@localhost")
        tracker.discard("t", future)

        late = reply("a@localhost", "too late", "t")
        assert tracker.is_reply(late)
        assert tracker.resolve(late)
        assert not future.done()

    @pytest.mark.asyncio
    async def test_the_reply_of_the_agent_that_took_over_the_conversation(self):
        tracker = RequestTracker()
        future = tracker.expect("t", "triage@localhost")

        assert tracker.resolve(reply("billing@localhost", "paid", "t", **{HANDOFF_FROM: "triage@localhost"}))
        assert future.result().body == "paid"

    @pytest.mark.asyncio
    async def test_reply_template(self):
        tracker = RequestTracker()
        tracker.expect("t", "a@localhost")
        template = ReplyTemplate(tracker)

        assert template.match(reply("a@localhost", "x", "t"))
        assert not template.match(reply("a@localhost", "x", "u"))


class TestSendRequest:
    @pytest.mark.asyncio
    async def test_sends_the_request_and_returns_the_reply(self):
        tracker = RequestTracker()
        sent = []

        async def send(msg):
            sent.append(msg)
            asyncio.get_running_loop().call_soon(tracker.resolve, reply(str(msg.to), "pong", msg.thread))

        answer = await send_request(tracker, send, "a@localhost", "ping", "t", metadata={"topic": "x"})

        assert answer.body == "pong"
        assert sent[0].body == "ping" and sent[0].thread == "t"
        assert sent[0].get_metadata("message_type") == "llm"
        assert sent[0].get_metadata("performative") == "request"
        assert sent[0].get_metadata("topic") == "x"
        assert tracker.pending_count() == 0

    @pytest.mark.asyncio
    async def test_returns_none_when_the_reply_does_not_arrive_in_time(self):
        tracker = RequestTracker()

        assert await send_request(tracker, AsyncMock(), "a@localhost", "ping", "t", timeout=0.01) is None
        assert tracker.pending_count() == 0


def running_behaviour(provider, jid="me@localhost", **kwargs) -> LLMBehaviour:
    """A behaviour that answers requests as if it were running in an agent."""
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.agent = SimpleNamespace(jid=SimpleNamespace(bare=jid))
    behaviour._reply_receiver = object()
    return behaviour


def answer_requests(behaviour: LLMBehaviour, answers: dict) -> list:
    """Make ``behaviour.send`` answer each request with ``answers[to](body)``."""
    sent = []

    async def send(msg):
        sent.append(msg)
        answer = answers.get(str(msg.to))
        if answer is not None:
            asyncio.get_running_loop().call_soon(
                behaviour.requests.resolve, reply(str(msg.to), answer(msg.body), msg.thread)
            )

    behaviour.send = send
    return sent


class TestAskAgent:
    @pytest.mark.asyncio
    async def test_ask_agent_needs_a_running_behaviour(self):
        behaviour = LLMBehaviour(llm_provider=ScriptedProvider([]))

        with pytest.raises(RuntimeError):
            await behaviour.ask_agent("a@localhost", "hi")

    @pytest.mark.asyncio
    async def test_the_requests_of_a_conversation_share_a_thread(self):
        behaviour = running_behaviour(ScriptedProvider([]))
        sent = answer_requests(behaviour, {"a@localhost": lambda body: body.upper()})

        assert await behaviour.ask_agent("a@localhost", "one", conversation_id="c") == "ONE"
        assert await behaviour.ask_agent("a@localhost", "two", conversation_id="c") == "TWO"
        assert [m.thread for m in sent] == ["c:a@localhost", "c:a@localhost"]

    @pytest.mark.asyncio
    async def test_replies_are_not_processed_as_new_messages(self):
        behaviour = running_behaviour(ScriptedProvider(["should not be called"]))
        behaviour.send = AsyncMock()
        behaviour.requests.expect("c:a@localhost", "a@localhost")

        behaviour.receive = AsyncMock(return_value=reply("a@localhost", "late", "c:a@localhost"))
        await behaviour.run()
        await behaviour.wait_pending()

        behaviour.send.assert_not_called()


class TestAgentTool:
    def test_name_description_and_parameters(self):
        tool = AgentTool("translator@localhost", description="Translates texts")

        assert tool.name == "ask_translator"
        assert tool.description.startswith("Translates texts")
        assert tool.parameters["required"] == ["message"]
        assert AgentTool("x@localhost", name="custom").name == "custom"

    @pytest.mark.asyncio
    async def test_the_llm_asks_another_agent(self):
        provider = ScriptedProvider([tool_call("ask_translator", message="hola"), "It means hello"])
        behaviour = running_behaviour(provider, tools=[AgentTool("translator@localhost")])
        sent = answer_requests(behaviour, {"translator@localhost": lambda body: f"EN: {body}"})

        behaviour.receive = AsyncMock(return_value=reply("user@localhost", "Translate hola", "conv"))
        await behaviour.run()
        await behaviour.wait_pending()

        request, answer = sent
        assert (str(request.to), request.body, request.thread) == (
            "translator@localhost",
            "hola",
            "conv:translator@localhost",
        )
        assert (str(answer.to), answer.body) == ("user@localhost", "It means hello")
        tool_results = [m["content"] for m in behaviour.context.get_conversation_history("conv") if m["role"] == "tool"]
        assert tool_results == ["EN: hola"]

    @pytest.mark.asyncio
    async def test_without_context_each_call_is_a_new_conversation(self):
        behaviour = running_behaviour(ScriptedProvider([]))
        sent = answer_requests(behaviour, {"a@localhost": lambda body: "ok"})
        tool = AgentTool("a@localhost", keep_context=False)
        ctx = SimpleNamespace(behaviour=behaviour, conversation_id="conv")

        assert await tool.execute(message="x", _tool_context=ctx) == "ok"
        assert sent[0].thread.startswith("request-")

    @pytest.mark.asyncio
    async def test_timeout_and_misuse(self):
        behaviour = running_behaviour(ScriptedProvider([]))
        behaviour.send = AsyncMock()
        ctx = SimpleNamespace(behaviour=behaviour, conversation_id="conv")

        assert "did not answer" in await AgentTool("a@localhost", timeout=0.01).execute(message="x", _tool_context=ctx)
        assert "only be used" in await AgentTool("a@localhost").execute(message="x", _tool_context=None)

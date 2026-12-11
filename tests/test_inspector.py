"""The llm.* events of an LLMBehaviour and the LLM inspector of the web interface."""

from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from spade.message import Message

from spade_llm import AgentHooks, ScriptedProvider, ToolContext, tool, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.events import MAX_TEXT, preview, tool_calls_info
from spade_llm.guardrails import KeywordGuardrail

AGENT = "llm@localhost"
USER = "user@localhost"


class Events:
    """Stands for the event bus of a SPADE agent (``agent.events``)."""

    def __init__(self) -> None:
        self.published: List[SimpleNamespace] = []
        self.counts: Dict[str, int] = {}

    def publish(self, kind: str, message: Any = None, **data: Any) -> None:
        self.published.append(SimpleNamespace(kind=kind, data=data))
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def kinds(self) -> List[str]:
        return [e.kind for e in self.published]

    def of(self, kind: str) -> List[Dict[str, Any]]:
        return [e.data for e in self.published if e.kind == kind]


class FakeAgent:
    def __init__(self, events: Any = None) -> None:
        if events is not None:
            self.events = events
        self.jid = SimpleNamespace(bare=AGENT)
        self.behaviours: List[Any] = []
        self.presence = object()

    def is_alive(self) -> bool:
        return True


def user_message(body: str, thread: str = "conv") -> Message:
    msg = Message(to=AGENT, sender=USER, body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


def make_behaviour(provider, events: Any = None, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.send = AsyncMock()
    behaviour.agent = FakeAgent(events)
    behaviour.agent.behaviours.append(behaviour)
    queue: List[Message] = []
    behaviour.enqueue = AsyncMock(side_effect=queue.append)
    behaviour.queued = queue
    return behaviour


async def deliver(behaviour: LLMBehaviour, *messages: Message) -> None:
    for msg in messages:
        behaviour.receive = AsyncMock(return_value=msg)
        await behaviour.run()
    await behaviour.wait_pending()


@tool
def get_weather(city: str) -> str:
    """The weather in a city."""
    return f"sunny in {city}"


@tool
def broken(city: str) -> str:
    """A tool that fails."""
    raise ValueError("no data")


@tool
def book(restaurant: str, ctx: ToolContext) -> str:
    """Book a table."""
    people = ctx.interrupt("For how many people?")
    return f"Table for {people} at {restaurant}"


class TestHelpers:
    def test_preview_cuts_long_texts(self):
        text = preview("x" * (MAX_TEXT + 10))
        assert text.startswith("x" * MAX_TEXT) and text.endswith("(10 more characters)")

    def test_preview_of_structures_is_json(self):
        assert preview({"a": [1, 2]}) == '{"a": [1, 2]}'
        assert preview(None) is None

    def test_tool_calls_info(self):
        info = tool_calls_info([{"id": "c1", "name": "f", "arguments": {"x": 1}}])
        assert info == [{"id": "c1", "name": "f", "arguments": '{"x": 1}'}]


class TestEvents:
    async def test_a_message_answered_with_a_tool(self):
        events = Events()
        provider = ScriptedProvider([tool_call("get_weather", city="Valencia"), "It is sunny"])
        behaviour = make_behaviour(provider, events, tools=[get_weather])

        await deliver(behaviour, user_message("weather?"))

        assert events.kinds() == [
            "llm.message",
            "llm.conversation",
            "llm.model.request",
            "llm.model.response",
            "llm.tool.call",
            "llm.tool.result",
            "llm.model.request",
            "llm.model.response",
            "llm.response",
        ]
        assert all(e.data["conversation"] == "conv" for e in events.published)
        assert events.of("llm.message")[0]["body"] == "weather?"
        first, second = events.of("llm.model.response")
        assert first["tool_calls"][0]["name"] == "get_weather" and first["source"] == "provider"
        assert second["text"] == "It is sunny"
        [request] = events.of("llm.model.request")[:1]
        assert request["tools"] == ["get_weather"] and request["model"] == "scripted"
        [result] = events.of("llm.tool.result")
        assert result["status"] == "ok" and result["result"] == "sunny in Valencia"
        [response] = events.of("llm.response")
        assert response["recipients"] == [USER] and response["text"] == "It is sunny"

    async def test_nothing_is_published_without_trace_or_event_bus(self):
        events = Events()
        behaviour = make_behaviour(ScriptedProvider(["hi"]), events, trace=False)
        await deliver(behaviour, user_message("hello"))
        assert events.published == []

        behaviour = make_behaviour(ScriptedProvider(["hi"]))  # an agent without events
        await deliver(behaviour, user_message("hello"))
        assert behaviour.send.await_count == 1

    async def test_the_events_have_the_trace_of_the_message(self):
        events = Events()
        behaviour = make_behaviour(ScriptedProvider(["hi"]), events)
        traced = user_message("hello")
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        traced.set_metadata("traceparent", f"00-{trace_id}-00f067aa0ba902b7-01")

        await deliver(behaviour, traced)

        assert events.published
        assert all(e.data.get("trace_id") == trace_id for e in events.published)

    async def test_no_trace_id_without_a_trace(self):
        events = Events()
        behaviour = make_behaviour(ScriptedProvider(["hi"]), events)
        await deliver(behaviour, user_message("hello"))
        assert all("trace_id" not in e.data for e in events.published)

    async def test_a_failing_tool(self):
        events = Events()
        provider = ScriptedProvider([tool_call("broken", city="X"), "Sorry"])
        behaviour = make_behaviour(provider, events, tools=[broken])
        await deliver(behaviour, user_message("go"))
        [result] = events.of("llm.tool.result")
        assert result["status"] == "error" and "no data" in result["result"]

    async def test_a_failing_llm_call_ends_the_conversation_with_an_error(self):
        events = Events()

        def fail(messages, tools):
            raise RuntimeError("model down")

        behaviour = make_behaviour(ScriptedProvider([fail]), events)
        await deliver(behaviour, user_message("go"))
        [error] = events.of("llm.model.error")
        assert "model down" in error["error"]
        ended = events.of("llm.conversation")[-1]
        assert ended["state"] == "error" and "RuntimeError" in ended["detail"]

    async def test_a_guardrail_says_its_name(self):
        events = Events()
        triggered = []
        behaviour = make_behaviour(
            ScriptedProvider(["hi"]),
            events,
            input_guardrails=[KeywordGuardrail("no_secrets", ["password"])],
            on_guardrail_trigger=triggered.append,
        )
        await deliver(behaviour, user_message("the password is 1234"))
        [guardrail] = events.of("llm.guardrail")
        assert guardrail["guardrail"] == "no_secrets"
        assert guardrail["stage"] == "input" and guardrail["action"] == "block"
        assert len(triggered) == 1  # the callback of the user is still called
        assert "llm.model.request" not in events.kinds()

    async def test_an_answer_of_a_hook_is_not_an_llm_call(self):
        class Cache(AgentHooks):
            def before_model(self, ctx, request):
                return {"text": "cached", "tool_calls": []}

        events = Events()
        behaviour = make_behaviour(ScriptedProvider(["never"]), events, hooks=[Cache()])
        await deliver(behaviour, user_message("hello"))
        assert "llm.model.request" not in events.kinds()
        [response] = events.of("llm.model.response")
        assert response["source"] == "hook" and response["text"] == "cached"

    async def test_an_interrupt_answered_from_the_web(self):
        events = Events()
        provider = ScriptedProvider(
            [tool_call("book", restaurant="La Pepica"), lambda messages, tools: messages[-1]["content"]]
        )
        behaviour = make_behaviour(provider, events, tools=[book])
        await deliver(behaviour, user_message("book a table"))

        [interrupt] = events.of("llm.interrupt")
        assert interrupt["question"] == "For how many people?" and interrupt["to"] == USER
        assert interrupt["type"] == "input"
        assert events.of("llm.tool.result")[0]["status"] == "interrupted"

        assert not await behaviour.answer_interrupt("interrupt-unknown", "4")
        assert await behaviour.answer_interrupt(interrupt["interrupt"], "4", via="web")
        await deliver(behaviour, *behaviour.queued)

        [answered] = events.of("llm.interrupt.answered")
        assert answered["answer"] == "4" and answered["via"] == "web"
        assert events.of("llm.response")[-1]["text"] == "Table for 4 at La Pepica"


class TestInspector:
    @pytest.fixture(autouse=True)
    def needs_web_extensions(self):
        pytest.importorskip("spade.web.extensions")

    async def client(self, behaviour: LLMBehaviour) -> TestClient:
        from spade_llm.web import LLMWebExtension

        extension = LLMWebExtension()
        extension.agent = behaviour.agent
        app = web.Application()
        extension.routes(app.router)
        client = TestClient(TestServer(app))
        await client.start_server()
        return client

    async def test_state_conversation_and_answer(self):
        events = Events()
        provider = ScriptedProvider(
            [tool_call("book", restaurant="La Pepica"), lambda messages, tools: messages[-1]["content"]]
        )
        behaviour = make_behaviour(
            provider, events, tools=[book, get_weather], input_guardrails=[KeywordGuardrail("kw", ["x"])]
        )
        await deliver(behaviour, user_message("book a table"))
        client = await self.client(behaviour)
        try:
            state = await (await client.get("/spade/api/llm")).json()
            [info] = state["behaviours"]
            assert info["provider"]["model"] == "scripted"
            assert [t["name"] for t in info["tools"]] == ["book", "get_weather"]
            assert info["guardrails"] == {"input": ["kw"], "output": []}
            [conversation] = info["conversations"]
            assert conversation["id"] == "conv" and conversation["state"] == "interrupted"
            [pending] = info["interrupts"]
            assert state["counts"]["llm.interrupt"] == 1

            detail = await (await client.get("/spade/api/llm/conversations/conv")).json()
            # the result of the interrupted tool call comes with the answer
            assert [m["role"] for m in detail["history"]] == ["user", "assistant"]
            assert detail["history"][1]["tool_calls"][0]["name"] == "book"
            assert detail["pending"]["id"] == pending["id"]
            assert (await client.get("/spade/api/llm/conversations/nope")).status == 404

            # A reset needs the question answered first
            reset = await client.post("/spade/api/llm/conversations/conv/reset", json={})
            assert reset.status == 409

            url = f"/spade/api/llm/interrupts/{pending['id']}"
            assert (await client.post(url, data="4")).status == 415  # JSON only
            assert (await client.post(url, json={"answer": " "})).status == 400
            assert (await client.post("/spade/api/llm/interrupts/nope", json={"answer": "4"})).status == 404
            assert (await client.post(url, json={"answer": "4"})).status == 200
            await deliver(behaviour, *behaviour.queued)
            assert events.of("llm.interrupt.answered")[0]["via"] == "web"
            assert behaviour.send.call_args_list[-1].args[0].body == "Table for 4 at La Pepica"
        finally:
            await client.close()

    def test_install_adds_the_extension_once(self):
        from spade.agent import Agent

        from spade_llm.web import install

        agent = Agent("someone@localhost", "secret")
        assert install(agent) and install(agent)
        assert list(agent.web.dashboard.extensions) == ["llm"]
        assert not install(FakeAgent())  # no web interface

    def test_an_llm_agent_has_the_inspector(self):
        from spade_llm import LLMAgent

        agent = LLMAgent("assistant@localhost", "secret", provider=ScriptedProvider())
        assert "llm" in agent.web.dashboard.extensions
        agent = LLMAgent("other@localhost", "secret", provider=ScriptedProvider(), trace=False)
        assert "llm" not in agent.web.dashboard.extensions

    async def test_a_behaviour_adds_the_inspector_when_it_starts(self):
        from spade.agent import Agent

        agent = Agent("someone@localhost", "secret")
        behaviour = LLMBehaviour(llm_provider=ScriptedProvider())
        behaviour.set_agent(agent)
        agent.add_behaviour = lambda *args, **kwargs: None
        await behaviour.on_start()
        assert "llm" in agent.web.dashboard.extensions

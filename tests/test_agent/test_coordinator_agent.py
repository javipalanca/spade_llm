"""Tests for CoordinatorAgent: delegation to subagents through requests, without polling."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from spade.message import Message

from spade_llm import AgentCard, ScriptedProvider, tool_call
from spade_llm.agent.coordinator_agent import CoordinatorAgent
from spade_llm.context import ContextManager


async def make_coordinator(provider, subagent_ids, answers=None, **kwargs) -> CoordinatorAgent:
    """
    A coordinator with its tools, whose subagents answer with ``answers[jid](body)``
    (a subagent without an answer does not reply).
    """
    coordinator = CoordinatorAgent(
        jid="coordinator@localhost", password="pwd", provider=provider, subagent_ids=subagent_ids, **kwargs
    )
    with patch.object(coordinator, "add_behaviour"):
        await coordinator.setup()
    behaviour = coordinator.llm_behaviour
    behaviour._reply_receiver = object()  # as if it were running
    sent = []

    async def send(msg):
        sent.append(msg)
        answer = (answers or {}).get(str(msg.to))
        if answer is not None and msg.get_metadata("performative") == "request":
            reply = Message(to="coordinator@localhost", sender=str(msg.to), body=answer(msg.body), thread=msg.thread)
            reply.set_metadata("message_type", "llm")
            asyncio.get_running_loop().call_soon(behaviour.requests.resolve, reply)

    behaviour.send = send
    coordinator.sent = sent
    return coordinator


def tool_of(coordinator, name):
    return next(t for t in coordinator.tools if t.name == name)


def user_message(body, thread="conv"):
    msg = Message(to="coordinator@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


class TestInitialization:
    def test_minimal(self, mock_llm_provider, subagent_ids):
        agent = CoordinatorAgent("coordinator@localhost", "pwd", provider=mock_llm_provider, subagent_ids=subagent_ids)

        assert agent.subagent_ids == set(subagent_ids)
        assert agent.agent_status == {agent_id: "idle" for agent_id in subagent_ids}
        assert agent.subagent_response_timeout == 120.0
        # A plain context: each conversation is a coordination of its own
        assert type(agent.context) is ContextManager
        # Conversations and tool calls run concurrently
        assert agent.llm_behaviour.concurrent_conversations
        assert agent.llm_behaviour.parallel_tool_calls

    def test_empty_subagents(self, mock_llm_provider):
        with pytest.raises(ValueError):
            CoordinatorAgent("coordinator@localhost", "pwd", provider=mock_llm_provider, subagent_ids=[])
        agent = CoordinatorAgent("coordinator@localhost", "pwd", provider=mock_llm_provider, discover_subagents=True)
        assert agent.subagent_ids == set()
        assert "directory" in agent.context.get_prompt("x")[0]["content"]

    def test_coordination_session_is_deprecated(self, mock_llm_provider, subagent_ids):
        with pytest.warns(DeprecationWarning):
            agent = CoordinatorAgent(
                "coordinator@localhost",
                "pwd",
                provider=mock_llm_provider,
                subagent_ids=subagent_ids,
                coordination_session="old",
            )
        assert not hasattr(agent, "coordination_session")

    def test_system_prompt(self, mock_llm_provider, subagent_ids):
        default = CoordinatorAgent("c@localhost", "pwd", provider=mock_llm_provider, subagent_ids=subagent_ids)
        prompt = default.context.get_prompt("x")[0]["content"]
        assert all(agent_id in prompt for agent_id in subagent_ids)
        assert "send_to_agents_parallel" in prompt

        custom = CoordinatorAgent(
            "c@localhost", "pwd", provider=mock_llm_provider, subagent_ids=subagent_ids, system_prompt="Custom"
        )
        assert custom.context.get_prompt("x")[0]["content"] == "Custom"

    def test_routing_function_is_kept(self, mock_llm_provider, subagent_ids):
        def route(msg, response, context):
            return "elsewhere@localhost"

        agent = CoordinatorAgent(
            "c@localhost", "pwd", provider=mock_llm_provider, subagent_ids=subagent_ids, routing_function=route
        )
        assert agent.routing_function is route
        assert (
            CoordinatorAgent(
                "c@localhost", "pwd", provider=mock_llm_provider, subagent_ids=subagent_ids
            ).routing_function
            is None
        )

    @pytest.mark.asyncio
    async def test_tools(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(mock_llm_provider, subagent_ids)

        names = [t.name for t in agent.tools]
        assert names == ["send_to_agent", "send_to_agents_parallel", "list_subagents", "complete_task"]


class TestDelegation:
    @pytest.mark.asyncio
    async def test_send_to_agent(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(mock_llm_provider, subagent_ids, {subagent_ids[0]: lambda body: body.upper()})

        result = await tool_of(agent, "send_to_agent").execute(agent_id=subagent_ids[0], message="calc")

        assert result == f"Response from {subagent_ids[0]}: CALC"
        (request,) = agent.sent
        assert str(request.to) == subagent_ids[0]
        assert request.get_metadata("message_type") == "llm"
        assert agent.agent_status[subagent_ids[0]] == "idle"

    @pytest.mark.asyncio
    async def test_unknown_subagent(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(mock_llm_provider, subagent_ids)

        result = await tool_of(agent, "send_to_agent").execute(agent_id="nobody@localhost", message="x")
        parallel = await tool_of(agent, "send_to_agents_parallel").execute(
            tasks=[{"agent_id": "nobody@localhost", "message": "a"}]
        )

        assert result == "Error: nobody@localhost is not a subagent of this coordinator"
        assert parallel == "Error: nobody@localhost are not subagents of this coordinator"
        assert agent.sent == []

    @pytest.mark.asyncio
    async def test_subagents_are_found_by_bare_jid_in_any_case(self, mock_llm_provider):
        agent = await make_coordinator(mock_llm_provider, ["Calc@localhost"], {"calc@localhost": lambda body: "42"})

        result = await tool_of(agent, "send_to_agent").execute(agent_id="calc@localhost/res", message="x")

        assert result == "Response from Calc@localhost: 42"

    @pytest.mark.asyncio
    async def test_parallel_tasks_run_at_the_same_time(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(
            mock_llm_provider, subagent_ids, {a: (lambda body, a=a: f"{a} did {body}") for a in subagent_ids[:2]}
        )
        statuses = []
        original = agent.llm_behaviour.send

        async def send(msg):
            await original(msg)
            statuses.append(dict(agent.agent_status))

        agent.llm_behaviour.send = send

        result = await tool_of(agent, "send_to_agents_parallel").execute(
            tasks=[{"agent_id": subagent_ids[0], "message": "a"}, {"agent_id": subagent_ids[1], "message": "b"}]
        )

        assert result == (
            f"Response from {subagent_ids[0]}: {subagent_ids[0]} did a\n\n"
            f"Response from {subagent_ids[1]}: {subagent_ids[1]} did b"
        )
        # Both were sent before any answer arrived
        assert statuses[-1][subagent_ids[0]] == statuses[-1][subagent_ids[1]] == "working"
        assert agent.agent_status[subagent_ids[0]] == agent.agent_status[subagent_ids[1]] == "idle"

    @pytest.mark.asyncio
    async def test_subagents_that_do_not_answer_in_time(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(mock_llm_provider, subagent_ids, subagent_response_timeout=0.01)

        single = await tool_of(agent, "send_to_agent").execute(agent_id=subagent_ids[0], message="a")
        parallel = await tool_of(agent, "send_to_agents_parallel").execute(
            tasks=[{"agent_id": subagent_ids[1], "message": "b"}]
        )

        assert (
            single == f"Response from {subagent_ids[0]}: Error: {subagent_ids[0]} did not respond within 0.01 seconds"
        )
        assert (
            parallel == f"Response from {subagent_ids[1]}: Error: {subagent_ids[1]} did not respond within 0.01 seconds"
        )
        assert agent.agent_status[subagent_ids[0]] == agent.agent_status[subagent_ids[1]] == "timeout"

    @pytest.mark.asyncio
    async def test_list_subagents(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(mock_llm_provider, subagent_ids)
        agent.agent_status[subagent_ids[1]] = "working"

        listing = await tool_of(agent, "list_subagents").execute()

        assert listing.splitlines() == [
            "Subagents:",
            f"- {subagent_ids[0]} (idle)",
            f"- {subagent_ids[1]} (working)",
            f"- {subagent_ids[2]} (idle)",
        ]

    @pytest.mark.asyncio
    async def test_complete_task_is_harmless(self, mock_llm_provider, subagent_ids):
        agent = await make_coordinator(mock_llm_provider, subagent_ids)

        assert await tool_of(agent, "complete_task").execute() == "Task completed."


class TestCoordination:
    @pytest.mark.asyncio
    async def test_the_answer_goes_to_the_user(self, subagent_ids):
        provider = ScriptedProvider(
            [tool_call("send_to_agent", agent_id=subagent_ids[0], message="2+2"), "The result is 4"]
        )
        agent = await make_coordinator(provider, subagent_ids, {subagent_ids[0]: lambda body: "4"})

        agent.llm_behaviour.receive = AsyncMock(return_value=user_message("What is 2+2?"))
        await agent.llm_behaviour.run()
        await agent.llm_behaviour.wait_pending()

        request, answer = agent.sent
        assert request.thread == f"conv:{subagent_ids[0]}"
        assert (str(answer.to), answer.body, answer.thread) == ("user@localhost", "The result is 4", "conv")

    @pytest.mark.asyncio
    async def test_each_conversation_has_its_own_threads(self, subagent_ids):
        def ask(messages, tools):
            if messages[-1]["role"] == "tool":
                return f"done: {messages[-1]['content']}"
            return tool_call("send_to_agent", agent_id=subagent_ids[0], message=messages[-1]["content"])

        agent = await make_coordinator(
            ScriptedProvider([], default=ask), subagent_ids, {subagent_ids[0]: lambda body: f"[{body}]"}
        )

        for body, thread in (("one", "c1"), ("two", "c2")):
            agent.llm_behaviour.receive = AsyncMock(return_value=user_message(body, thread))
            await agent.llm_behaviour.run()
        await agent.llm_behaviour.wait_pending()

        requests = [m for m in agent.sent if m.get_metadata("performative") == "request"]
        answers = {m.thread: m.body for m in agent.sent if m.get_metadata("performative") != "request"}
        assert sorted(m.thread for m in requests) == [f"c1:{subagent_ids[0]}", f"c2:{subagent_ids[0]}"]
        assert answers == {
            "c1": f"done: Response from {subagent_ids[0]}: [one]",
            "c2": f"done: Response from {subagent_ids[0]}: [two]",
        }


class TestDiscoveredSubagents:
    @pytest.mark.asyncio
    async def test_agents_of_the_directory_are_subagents(self, mock_llm_provider):
        agent = await make_coordinator(
            mock_llm_provider,
            ["fixed@localhost"],
            {"writer@localhost": lambda body: "written"},
            discover_subagents=True,
        )
        cards = [
            AgentCard("writer@localhost", description="Writes reports"),
            AgentCard("coordinator@localhost", description="Itself"),
        ]
        agent.find_agents = AsyncMock(return_value=cards)

        listing = await tool_of(agent, "list_subagents").execute()
        result = await tool_of(agent, "send_to_agent").execute(agent_id="writer@localhost", message="report")

        assert listing.splitlines() == [
            "Subagents:",
            "- fixed@localhost (idle)",
            "- writer@localhost (idle) - Writes reports",
        ]
        assert result == "Response from writer@localhost: written"

    @pytest.mark.asyncio
    async def test_an_unreadable_directory(self, mock_llm_provider):
        agent = await make_coordinator(mock_llm_provider, ["fixed@localhost"], discover_subagents=True)
        agent.find_agents = AsyncMock(side_effect=RuntimeError("no pubsub"))

        assert list(await agent.subagents()) == ["fixed@localhost"]

"""LLM agents started together at a barrier (SPADE 4.3 or later)."""

import asyncio
from unittest.mock import patch

import pytest
import spade
from spade.message import Message

from spade_llm import ScriptedProvider

from .factories import MockedLLMAgent

pytestmark = pytest.mark.skipif(not hasattr(spade, "Barrier"), reason="SPADE without barriers")


@pytest.fixture(autouse=True)
def no_presence():
    """The presences that tell the barrier are not sent (no server)."""
    with patch("spade.barrier._Participant.send"):
        yield


def question(to: str, body: str) -> Message:
    msg = Message(to=to, sender="user@localhost", body=body, thread="t1")
    msg.set_metadata("message_type", "llm")
    return msg


async def eventually(condition, timeout: float = 2.0) -> bool:
    for _ in range(int(timeout / 0.01)):
        if condition():
            return True
        await asyncio.sleep(0.01)
    return False


@pytest.mark.asyncio
async def test_an_llm_agent_answers_only_once_everybody_is_there():
    provider = ScriptedProvider(["Hello!"])
    assistant = MockedLLMAgent("assistant@localhost", "secret", provider=provider)
    expert = MockedLLMAgent("expert@localhost", "secret", provider=ScriptedProvider([]))
    barrier = spade.Barrier("team", [assistant.jid, expert.jid])

    await assistant.start(barrier=barrier)
    assert assistant.waiting_at_barrier
    # a question that arrives while it waits is kept, not answered yet
    assistant.dispatch(question("assistant@localhost", "Hi"))
    await asyncio.sleep(0.2)
    assert provider.calls == []

    await expert.start(barrier=barrier)

    assert await eventually(lambda: len(provider.calls) == 1)
    assert await eventually(lambda: assistant.llm_behaviour.send.await_count == 1)
    reply = assistant.llm_behaviour.send.await_args.args[0]
    assert (str(reply.to), reply.body) == ("user@localhost", "Hello!")
    await assistant.stop()
    await expert.stop()


@pytest.mark.asyncio
async def test_start_agents_with_a_barrier():
    agents = [MockedLLMAgent(f"agent{i}@localhost", "secret", provider=ScriptedProvider([])) for i in range(3)]

    await spade.start_agents(agents, barrier=True)

    assert all(agent.is_alive() and not agent.waiting_at_barrier for agent in agents)
    assert all(agent.llm_behaviour.is_running for agent in agents)
    for agent in agents:
        await agent.stop()

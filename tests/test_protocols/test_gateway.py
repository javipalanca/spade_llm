"""The gateway agent: requests from clients outside XMPP to SPADE agents."""

import asyncio

import pytest
from spade.message import Message

from spade_llm.multiagent import ReplyTemplate
from spade_llm.protocols import GatewayAgent


@pytest.fixture
def gateway(monkeypatch):
    """A gateway whose messages are captured instead of sent."""
    agent = GatewayAgent("gateway@localhost", "pwd", timeout=5)
    sent = []

    class Receiver:
        async def send(self, msg):
            sent.append(msg)

    agent._receiver = Receiver()
    agent.sent = sent
    monkeypatch.setattr(agent, "is_alive", lambda: True)
    return agent


def answer(request: Message, body: str) -> Message:
    reply = Message(to="gateway@localhost", sender=f"{request.to}/res", body=body, thread=request.thread)
    reply.set_metadata("message_type", "llm")
    return reply


class TestGatewayAgent:
    @pytest.mark.asyncio
    async def test_ask_waits_for_the_answer(self, gateway):
        task = asyncio.create_task(gateway.ask("writer@localhost", "hello", conversation_id="c1"))
        await asyncio.sleep(0)
        (request,) = gateway.sent

        assert gateway.requests.resolve(answer(request, "hi"))
        assert await task == "hi"
        assert request.thread == "c1:writer@localhost"
        assert request.body == "hello"
        assert request.get_metadata("message_type") == "llm"
        assert request.get_metadata("performative") == "request"

    @pytest.mark.asyncio
    async def test_without_conversation_each_request_is_new(self, gateway):
        tasks = [asyncio.create_task(gateway.ask("writer@localhost", "x", timeout=0.05)) for _ in range(2)]
        await asyncio.gather(*tasks)

        assert gateway.sent[0].thread != gateway.sent[1].thread

    @pytest.mark.asyncio
    async def test_no_answer_in_time_is_none(self, gateway):
        assert await gateway.ask("writer@localhost", "hello", timeout=0.05) is None
        assert gateway.requests.pending_count() == 0

    @pytest.mark.asyncio
    async def test_the_default_timeout_is_the_one_of_the_gateway(self, gateway, monkeypatch):
        seen = {}

        async def fake_send_request(tracker, send, to, body, thread, timeout, metadata=None):
            seen["timeout"] = timeout
            return None

        monkeypatch.setattr("spade_llm.protocols.gateway.send_request", fake_send_request)
        await gateway.ask("writer@localhost", "hello")
        assert seen["timeout"] == 5

    @pytest.mark.asyncio
    async def test_a_gateway_not_running_cannot_ask(self):
        with pytest.raises(RuntimeError, match="not running"):
            await GatewayAgent("gateway@localhost", "pwd").ask("writer@localhost", "hello")

    @pytest.mark.asyncio
    async def test_setup_receives_the_replies(self):
        agent = GatewayAgent("gateway@localhost", "pwd")
        added = []
        agent.add_behaviour = lambda behaviour, template=None: added.append((behaviour, template))

        await agent.setup()

        ((behaviour, template),) = added
        assert behaviour is agent._receiver and behaviour.tracker is agent.requests
        assert isinstance(template, ReplyTemplate)

    @pytest.mark.asyncio
    async def test_directory(self, monkeypatch):
        agent = GatewayAgent("gateway@localhost", "pwd")

        class Directory:
            async def find(self, query, skill):
                return [f"{query}/{skill}"]

            async def get(self, jid):
                return f"card of {jid}"

        monkeypatch.setattr("spade_llm.protocols.gateway.AgentDirectory", lambda agent: Directory())

        assert await agent.find_agents("words", "skill") == ["words/skill"]
        assert await agent.get_card("a@localhost") == "card of a@localhost"
        assert isinstance(agent.directory, Directory)

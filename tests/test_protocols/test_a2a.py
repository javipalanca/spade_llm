"""The A2A bridge: SPADE agents as A2A agents, and remote A2A agents in SPADE."""

import asyncio
import socket
from types import SimpleNamespace

import pytest

pytest.importorskip("a2a")

from a2a.types import (  # noqa: E402
    Artifact,
    Part,
    StreamResponse,
    Task,
    TaskArtifactUpdateEvent,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.types import Message as A2AMessage  # noqa: E402
from spade.message import Message  # noqa: E402

from spade_llm.multiagent import AgentCard  # noqa: E402
from spade_llm.protocols.a2a import (  # noqa: E402
    A2AAgentTool,
    A2AProxyAgent,
    A2AServer,
    RemoteA2AAgent,
    _ProxyBehaviour,
    from_a2a_card,
    response_text,
    to_a2a_card,
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeGateway:
    """Answers like an agent that remembers what it was told in each conversation."""

    def __init__(self, cards=None, answer=True):
        self.timeout = 120.0
        self.cards = cards or {}
        self.answer = answer
        self.calls = []
        self.said = {}

    async def ask(self, to, body, conversation_id=None, timeout=None):
        self.calls.append((to, body, conversation_id, timeout))
        if not self.answer:
            return None
        said = self.said.setdefault(conversation_id, [])
        said.append(body)
        return f"{to} knows: " + " | ".join(said)

    async def get_card(self, jid):
        return self.cards.get(jid)


@pytest.fixture
async def served():
    """An A2A server of a SPADE agent (through a fake gateway), and its gateway."""
    gateway = FakeGateway(
        cards={"writer@localhost": AgentCard(jid="writer@localhost", description="Writes", skills=["writing"])}
    )
    server = A2AServer(gateway, "writer@localhost", port=free_port())
    await server.start()
    yield server, gateway
    await server.stop()


class TestCards:
    def test_to_a2a_card(self):
        card = to_a2a_card(
            AgentCard(jid="writer@localhost", description="Writes", skills=["writing", "poems"]), "http://h:1/", "1.2"
        )

        assert (card.name, card.description, card.version) == ("writer", "Writes", "1.2")
        assert [s.name for s in card.skills] == ["writing", "poems"]
        (interface,) = card.supported_interfaces
        assert (interface.protocol_binding, interface.url, interface.protocol_version) == (
            "JSONRPC",
            "http://h:1/",
            "1.0",
        )
        assert not card.capabilities.streaming

    def test_an_agent_without_skills_has_one_skill(self):
        card = to_a2a_card(AgentCard(jid="writer@localhost"), "http://h:1/")

        assert card.description == "The SPADE agent writer@localhost"
        assert [s.name for s in card.skills] == ["writer"]

    def test_from_a2a_card(self):
        a2a_card = to_a2a_card(AgentCard(jid="x@localhost", description="Writes", skills=["writing"]), "http://h:1/")

        card = from_a2a_card(a2a_card, "proxy@localhost", "http://h:1/")

        assert card == AgentCard(
            jid="proxy@localhost",
            name="x",
            description="Writes",
            skills=["writing"],
            metadata={"a2a_url": "http://h:1/"},
        )


def text_artifact(artifact_id: str, text: str) -> Artifact:
    return Artifact(artifact_id=artifact_id, parts=[Part(text=text)])


class TestResponseText:
    def test_a_message(self):
        assert response_text([StreamResponse(message=A2AMessage(message_id="m", parts=[Part(text="hi")]))]) == "hi"

    def test_the_artifacts_of_a_task(self):
        task = Task(id="t", context_id="c", artifacts=[text_artifact("a", "one"), text_artifact("b", "two")])

        assert response_text([StreamResponse(task=task)]) == "one\ntwo"

    def test_streamed_artifacts(self):
        responses = [
            StreamResponse(artifact_update=TaskArtifactUpdateEvent(artifact=text_artifact("a", "Hel"))),
            StreamResponse(artifact_update=TaskArtifactUpdateEvent(artifact=text_artifact("a", "lo"), append=True)),
            StreamResponse(artifact_update=TaskArtifactUpdateEvent(artifact=text_artifact("b", "new"))),
            StreamResponse(artifact_update=TaskArtifactUpdateEvent(artifact=text_artifact("b", "newer"))),
        ]

        assert response_text(responses) == "Hello\nnewer"

    def test_the_last_status_without_artifacts(self):
        status = TaskStatus(message=A2AMessage(message_id="m", parts=[Part(text="failed: no quota")]))

        assert response_text([StreamResponse(status_update=TaskStatusUpdateEvent(status=status))]) == "failed: no quota"
        assert response_text([]) == ""


class TestA2AServer:
    @pytest.mark.asyncio
    async def test_the_card_comes_from_the_directory(self, served):
        server, _ = served

        card = await RemoteA2AAgent(server.url).get_card()

        assert (card.name, card.description) == ("writer", "Writes")
        assert [s.name for s in card.skills] == ["writing"]
        assert card.supported_interfaces[0].url == server.url

    @pytest.mark.asyncio
    async def test_a_context_is_a_conversation(self, served):
        server, gateway = served
        remote = RemoteA2AAgent(server.url)

        first = await remote.send("a", context_id="c1")
        second = await remote.send("b", context_id="c1")
        other = await remote.send("c", context_id="c2")

        assert (first, second, other) == (
            "writer@localhost knows: a",
            "writer@localhost knows: a | b",
            "writer@localhost knows: c",
        )
        assert [call[2] for call in gateway.calls] == ["c1", "c1", "c2"]

    @pytest.mark.asyncio
    async def test_without_a_context_the_server_makes_one(self, served):
        server, gateway = served

        await RemoteA2AAgent(server.url).send("a")

        assert gateway.calls[0][2]

    @pytest.mark.asyncio
    async def test_no_answer(self):
        server = A2AServer(FakeGateway(answer=False), "writer@localhost", port=free_port(), timeout=3)
        async with server:
            answer = await RemoteA2AAgent(server.url).send("a")

        assert answer == "Error: writer@localhost did not answer within 3 seconds"

    @pytest.mark.asyncio
    async def test_a_given_card_and_a_card_without_directory(self):
        gateway = FakeGateway()
        given = A2AServer(gateway, "a@localhost", card=AgentCard(jid="a@localhost", description="Given"))
        default = A2AServer(gateway, "b@localhost", url="https://public.example/b/")

        await given.app()
        await default.app()

        assert given.a2a_card.description == "Given"
        assert default.a2a_card.name == "b"
        assert default.a2a_card.supported_interfaces[0].url == "https://public.example/b/"

    @pytest.mark.asyncio
    async def test_a_port_in_use(self, served):
        server, gateway = served
        busy = A2AServer(gateway, "writer@localhost", port=server.port)

        with pytest.raises(RuntimeError, match="could not start"):
            await busy.start()

    @pytest.mark.asyncio
    async def test_start_twice_and_stop_twice(self, served):
        server, _ = served

        with pytest.raises(RuntimeError, match="already running"):
            await server.start()
        await server.stop()
        await server.stop()


class TestA2AAgentTool:
    @pytest.mark.asyncio
    async def test_from_url_uses_the_card(self, served):
        server, _ = served

        tool = await A2AAgentTool.from_url(server.url)

        assert tool.name == "ask_writer"
        assert tool.description.startswith("Writes Skills: writing. (Ask the A2A agent at")

    def test_the_default_name_comes_from_the_url(self):
        assert A2AAgentTool("http://localhost:9999/").name == "ask_localhost_9999"

    @pytest.mark.asyncio
    async def test_a_conversation_is_a_context(self, served):
        server, gateway = served
        tool = A2AAgentTool(server.url, name="ask_writer")
        context = SimpleNamespace(
            conversation_id="conv", behaviour=SimpleNamespace(agent=SimpleNamespace(jid="Me@localhost/r"))
        )

        await tool.execute(message="a", _tool_context=context)
        answer = await tool.execute(message="b", _tool_context=context)

        assert answer == "writer@localhost knows: a | b"
        assert gateway.calls[0][2] == "me@localhost/conv"

    @pytest.mark.asyncio
    async def test_without_context_each_call_is_new(self, served):
        server, gateway = served
        tool = A2AAgentTool(server.url, keep_context=False)
        context = SimpleNamespace(conversation_id="conv", behaviour=None)

        await tool.execute(message="a", _tool_context=context)
        answer = await tool.execute(message="b", _tool_context=context)

        assert answer == "writer@localhost knows: b"

    @pytest.mark.asyncio
    async def test_errors_are_answers(self):
        tool = A2AAgentTool(f"http://127.0.0.1:{free_port()}/")

        answer = await tool.execute(message="a")

        assert answer.startswith(f"Error: the A2A agent at {tool.remote.url} failed")

    @pytest.mark.asyncio
    async def test_timeout(self, monkeypatch):
        tool = A2AAgentTool("http://127.0.0.1:1/", timeout=2)

        async def slow(text, context_id=None):
            raise asyncio.TimeoutError()

        monkeypatch.setattr(tool.remote, "send", slow)

        assert await tool.execute(message="a") == (
            "Error: the A2A agent at http://127.0.0.1:1/ did not answer within 2 seconds"
        )


class TestA2AProxyAgent:
    @pytest.mark.asyncio
    async def test_a_thread_is_a_context(self, served):
        server, gateway = served
        behaviour = _ProxyBehaviour(RemoteA2AAgent(server.url))
        sent = []

        async def send(msg):
            sent.append(msg)

        behaviour.send = send
        for body in ("a", "b"):
            msg = Message(to="proxy@localhost", sender="asker@localhost/r", body=body, thread="t1")
            msg.set_metadata("message_type", "llm")
            msg.set_metadata("performative", "request")
            await behaviour._answer(msg)

        assert [m.body for m in sent] == ["writer@localhost knows: a", "writer@localhost knows: a | b"]
        assert str(sent[0].to) == "asker@localhost/r" and sent[0].thread == "t1"
        assert sent[0].get_metadata("message_type") == "llm"
        assert sent[0].get_metadata("performative") == "inform"
        assert gateway.calls[0][2] == "asker@localhost/t1"

    @pytest.mark.asyncio
    async def test_errors_are_answers(self):
        behaviour = _ProxyBehaviour(RemoteA2AAgent(f"http://127.0.0.1:{free_port()}/"))
        sent = []

        async def send(msg):
            sent.append(msg)

        behaviour.send = send
        await behaviour._answer(Message(to="proxy@localhost", sender="asker@localhost", body="a"))

        assert sent[0].body.startswith("Error: the A2A agent at")

    @pytest.mark.asyncio
    async def test_the_card_is_the_one_of_the_remote_agent(self, served):
        server, _ = served
        proxy = A2AProxyAgent("proxy@localhost", "pwd", url=server.url)

        card = await proxy.card()

        assert (card.jid, card.name, card.description, card.skills) == (
            "proxy@localhost",
            "writer",
            "Writes",
            ["writing"],
        )
        assert card.metadata == {"a2a_url": server.url}

    @pytest.mark.asyncio
    async def test_publish_card_errors_are_logged(self, monkeypatch):
        proxy = A2AProxyAgent("proxy@localhost", "pwd", url=f"http://127.0.0.1:{free_port()}/")

        class Directory:
            async def publish(self, card):
                return True

        monkeypatch.setattr("spade_llm.protocols.a2a.AgentDirectory", lambda agent: Directory())

        assert await proxy.publish_card() is False  # the remote agent is not reachable

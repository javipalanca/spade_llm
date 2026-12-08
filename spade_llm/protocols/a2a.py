"""
A2A (Agent2Agent protocol) bridge, with the official ``a2a-sdk``.

- :class:`A2AServer`: a SPADE agent served as an A2A agent (its card at
  ``/.well-known/agent-card.json`` and JSON-RPC ``SendMessage``), through a gateway.
- :class:`A2AAgentTool`: a remote A2A agent used as a tool of an ``LLMAgent``.
- :class:`A2AProxyAgent`: a remote A2A agent inside XMPP, as one more SPADE agent.

Needs the ``a2a`` extra: ``pip install "spade_llm[a2a]"``.
"""

import asyncio
import logging
import uuid
from typing import Any, Dict, Iterable, List, Optional, Set
from urllib.parse import urlparse

try:
    import httpx
    import uvicorn
    from a2a.client import A2ACardResolver, ClientConfig, create_client
    from a2a.helpers import get_artifact_text, get_message_text, new_text_message
    from a2a.server.agent_execution import AgentExecutor, RequestContext
    from a2a.server.events import EventQueue
    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
    from a2a.server.tasks import InMemoryTaskStore
    from a2a.types import AgentCapabilities, AgentInterface, AgentSkill, Part, Role, SendMessageRequest, StreamResponse
    from a2a.types import AgentCard as A2ACard
    from a2a.types import Message as A2AMessage
    from a2a.utils.errors import UnsupportedOperationError
    from starlette.applications import Starlette
except ImportError as e:  # pragma: no cover - depends on the installed extras
    raise ImportError('The A2A bridge needs the a2a extra: pip install "spade_llm[a2a]"') from e

from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import Template

from ..multiagent.directory import AgentCard, AgentDirectory
from ..multiagent.handoff import _identifier
from ..multiagent.requests import DEFAULT_REQUEST_TIMEOUT, bare_jid
from ..tools.llm_tool import LLMTool
from ..version import __version__
from .gateway import GatewayAgent

logger = logging.getLogger("spade_llm.protocols")

#: The version of the A2A protocol of the cards
A2A_PROTOCOL_VERSION = "1.0"

_DEFAULT = object()


# ----------------------------------------------------------------------
# Cards
# ----------------------------------------------------------------------


def to_a2a_card(card: AgentCard, url: str, version: str = __version__, streaming: bool = False) -> A2ACard:
    """
    The A2A card of a SPADE agent, from its card in the directory.

    Args:
        card: The card of the agent.
        url: The URL of its A2A endpoint.
        version: The version of the agent.
        streaming: Whether the endpoint streams its answers.
    """
    skills = [AgentSkill(id=_identifier(skill), name=skill, description=skill, tags=[skill]) for skill in card.skills]
    if not skills:
        skills = [
            AgentSkill(
                id=_identifier(card.name),
                name=card.name,
                description=card.description or f"Ask {card.name}",
                tags=[card.name],
            )
        ]
    return A2ACard(
        name=card.name,
        description=card.description or f"The SPADE agent {card.jid}",
        version=version,
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version=A2A_PROTOCOL_VERSION)
        ],
        capabilities=AgentCapabilities(streaming=streaming),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=skills,
    )


def from_a2a_card(card: A2ACard, jid: str, url: Optional[str] = None) -> AgentCard:
    """
    The card in the directory of a remote A2A agent, published by the SPADE agent ``jid``.

    The URL of the A2A endpoint is in ``metadata["a2a_url"]``.
    """
    metadata: Dict[str, Any] = {"a2a_url": url} if url else {}
    return AgentCard(
        jid=jid,
        name=card.name,
        description=card.description,
        skills=[skill.name for skill in card.skills],
        metadata=metadata,
    )


# ----------------------------------------------------------------------
# Client: remote A2A agents
# ----------------------------------------------------------------------


def response_text(responses: Iterable[StreamResponse]) -> str:
    """
    The text of the answer of an A2A agent, from the responses to a request.

    The answer is the text of its message; if it answered with a task, the text of
    the artifacts of the task (or of its last status, e.g. an error).
    """
    message: Optional[str] = None
    artifacts: Dict[str, str] = {}
    status = ""
    for response in responses:
        if response.HasField("message"):
            message = get_message_text(response.message)
        elif response.HasField("task"):
            for artifact in response.task.artifacts:
                artifacts[artifact.artifact_id] = get_artifact_text(artifact)
            if response.task.status.HasField("message"):
                status = get_message_text(response.task.status.message)
        elif response.HasField("artifact_update"):
            update = response.artifact_update
            text = get_artifact_text(update.artifact)
            key = update.artifact.artifact_id
            artifacts[key] = artifacts.get(key, "") + text if update.append else text
        elif response.HasField("status_update") and response.status_update.status.HasField("message"):
            status = get_message_text(response.status_update.status.message)
    if message is not None:
        return message
    return "\n".join(text for text in artifacts.values() if text) or status


class RemoteA2AAgent:
    """
    A remote A2A agent: its card and the requests to it.

    Example:
        ```python
        remote = RemoteA2AAgent("http://localhost:9999/")
        card = await remote.get_card()
        answer = await remote.send("Hello", context_id="c1")
        ```
    """

    def __init__(self, url: str, timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT, streaming: bool = False):
        """
        Args:
            url: The base URL of the agent (its card is at ``/.well-known/agent-card.json``).
            timeout: Seconds to wait for an answer (``None`` waits forever).
            streaming: Use streaming if the agent supports it (the answer is the same).
        """
        self.url = url
        self.timeout = timeout
        self.streaming = streaming
        self._card: Optional[A2ACard] = None
        self._lock = asyncio.Lock()

    async def get_card(self, refresh: bool = False) -> A2ACard:
        """The card of the agent (fetched once)."""
        async with self._lock:
            if self._card is None or refresh:
                async with httpx.AsyncClient(timeout=30.0) as http:
                    self._card = await A2ACardResolver(http, self.url).get_agent_card()
            return self._card

    async def send(self, text: str, context_id: Optional[str] = None) -> str:
        """
        Send a text to the agent and get the text of its answer.

        Args:
            text: The request.
            context_id: The conversation: the requests with the same context are one
                conversation for the agent. ``None``: a new one.

        Raises:
            asyncio.TimeoutError: The answer did not arrive in time.
            Exception: The errors of the A2A client (e.g. the agent is not reachable).
        """
        card = await self.get_card()
        request = SendMessageRequest(
            message=A2AMessage(
                role=Role.ROLE_USER,
                message_id=uuid.uuid4().hex,
                context_id=context_id or "",
                parts=[Part(text=text)],
            )
        )
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            client = await create_client(card, client_config=ClientConfig(httpx_client=http, streaming=self.streaming))
            try:
                responses = await asyncio.wait_for(self._collect(client, request), self.timeout)
            finally:
                await client.close()
        return response_text(responses)

    @staticmethod
    async def _collect(client: Any, request: SendMessageRequest) -> List[StreamResponse]:
        return [response async for response in client.send_message(request)]


def _default_tool_name(url: str) -> str:
    netloc = urlparse(url).netloc or url
    return f"ask_{_identifier(netloc)}"


def _card_description(card: A2ACard) -> str:
    text = card.description or card.name
    skills = [skill.name for skill in card.skills if skill.name]
    if skills:
        text += " Skills: " + ", ".join(skills) + "."
    return text


class A2AAgentTool(LLMTool):
    """
    A remote A2A agent used as a tool: the LLM asks it something and gets its answer.

    The requests of one conversation share an A2A context, so the remote agent keeps
    the context of what it was asked before.

    Example:
        ```python
        weather = await A2AAgentTool.from_url("http://localhost:9999/")
        assistant = LLMAgent("assistant@localhost", "pwd", provider=provider, tools=[weather])
        ```
    """

    accepts_tool_context = True

    def __init__(
        self,
        url: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        keep_context: bool = True,
    ):
        """
        Args:
            url: The base URL of the A2A agent.
            name: The name of the tool (default: ``ask_<host and port of the URL>``;
                :meth:`from_url` takes it from the card of the agent).
            description: What the agent does (the LLM reads it to choose the tool).
            timeout: Seconds to wait for the answer (``None`` waits forever).
            keep_context: Use one A2A context per conversation. With ``False`` each
                call is a new conversation.
        """
        self.remote = RemoteA2AAgent(url, timeout=timeout)
        self.keep_context = keep_context
        text = f"Ask the A2A agent at {url} and get its answer."
        if description:
            text = f"{description} ({text})"
        super().__init__(
            name=name or _default_tool_name(url),
            description=text,
            parameters={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "The request for the agent, with all the information it needs",
                    }
                },
                "required": ["message"],
            },
            func=self._ask,
        )

    @classmethod
    async def from_url(
        cls,
        url: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        keep_context: bool = True,
    ) -> "A2AAgentTool":
        """A tool whose name and description come from the card of the agent."""
        remote = RemoteA2AAgent(url, timeout=timeout)
        card = await remote.get_card()
        tool = cls(
            url,
            name=name or f"ask_{_identifier(card.name)}",
            description=description or _card_description(card),
            timeout=timeout,
            keep_context=keep_context,
        )
        tool.remote = remote
        return tool

    def _context_id(self, tool_context: Any) -> Optional[str]:
        conversation_id = getattr(tool_context, "conversation_id", None)
        if not self.keep_context or not conversation_id:
            return None
        agent = getattr(getattr(tool_context, "behaviour", None), "agent", None)
        owner = bare_jid(getattr(agent, "jid", "")) if agent is not None else ""
        return f"{owner}/{conversation_id}" if owner else str(conversation_id)

    async def _ask(self, message: str, _tool_context: Any = None) -> str:
        try:
            return await self.remote.send(message, context_id=self._context_id(_tool_context))
        except asyncio.TimeoutError:
            return f"Error: the A2A agent at {self.remote.url} did not answer within {self.remote.timeout} seconds"
        except Exception as e:
            logger.warning("Request to the A2A agent at %s failed: %s", self.remote.url, e)
            return f"Error: the A2A agent at {self.remote.url} failed: {e}"


class _ProxyBehaviour(CyclicBehaviour):
    """Answers the messages of the proxy with the answers of the remote agent."""

    def __init__(self, remote: RemoteA2AAgent):
        super().__init__()
        self.remote = remote
        self._tasks: Set[asyncio.Task] = set()

    async def run(self) -> None:
        msg = await self.receive(timeout=10)
        if msg is None or not msg.body:
            return
        # Each request is answered in its own task, so several are served at once
        task = asyncio.create_task(self._answer(msg))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _answer(self, msg: Message) -> None:
        context_id = f"{bare_jid(msg.sender)}/{msg.thread}" if msg.thread else None
        try:
            answer = await self.remote.send(msg.body, context_id=context_id)
        except asyncio.TimeoutError:
            answer = f"Error: the A2A agent at {self.remote.url} did not answer within {self.remote.timeout} seconds"
        except Exception as e:
            logger.warning("Request to the A2A agent at %s failed: %s", self.remote.url, e)
            answer = f"Error: the A2A agent at {self.remote.url} failed: {e}"
        reply = msg.make_reply()
        reply.body = answer
        reply.set_metadata("message_type", "llm")
        reply.set_metadata("performative", "inform")
        await self.send(reply)

    async def on_end(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


class A2AProxyAgent(Agent):
    """
    A remote A2A agent inside XMPP: a SPADE agent that answers with the answers of it.

    Other agents ask it like any agent (e.g. with an ``AgentTool`` or from a
    ``CoordinatorAgent``); a conversation (thread) is one A2A context. With
    ``directory=True`` it publishes a card made from the A2A card of the remote agent.

    Example:
        ```python
        proxy = A2AProxyAgent("weather@localhost", "pwd", url="http://localhost:9999/", directory=True)
        await proxy.start()
        ```
    """

    def __init__(
        self,
        jid: str,
        password: str,
        url: str,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        directory: bool = False,
        **kwargs: Any,
    ):
        """
        Args:
            jid: The JID of the proxy.
            password: Its password.
            url: The base URL of the remote A2A agent.
            timeout: Seconds to wait for its answers (``None`` waits forever).
            directory: Publish a card of the remote agent in the directory of agents.
            **kwargs: Other arguments of ``spade.agent.Agent``.
        """
        super().__init__(jid, password, **kwargs)
        self.remote = RemoteA2AAgent(url, timeout=timeout)
        self.directory: Optional[AgentDirectory] = None
        self._directory_option = directory
        self._card_published = False

    async def setup(self) -> None:
        template = Template()
        template.set_metadata("message_type", "llm")
        self.add_behaviour(_ProxyBehaviour(self.remote), template)
        if self._directory_option:
            await self.publish_card()

    async def card(self) -> AgentCard:
        """The card of the proxy: the one of the remote agent, with the JID of the proxy."""
        return from_a2a_card(await self.remote.get_card(), str(self.jid.bare), self.remote.url)

    async def publish_card(self) -> bool:
        """Publish the card in the directory of agents (errors are logged)."""
        if self.directory is None:
            self.directory = AgentDirectory(self)
        try:
            self._card_published = await self.directory.publish(await self.card())
        except Exception as e:
            logger.warning("The card of %s could not be published: %s", self.jid.bare, e)
            self._card_published = False
        return self._card_published

    async def stop(self, timeout: float = 5.0) -> None:
        if self._card_published and self.directory is not None and self.is_alive():
            try:
                await self.directory.remove()
            except Exception as e:
                logger.warning("The card of %s could not be removed: %s", self.jid.bare, e)
            self._card_published = False
        await super().stop(timeout)


# ----------------------------------------------------------------------
# Server: SPADE agents as A2A agents
# ----------------------------------------------------------------------


class SpadeAgentExecutor(AgentExecutor):
    """Answers A2A requests with the answers of a SPADE agent, asked through a gateway."""

    def __init__(self, gateway: GatewayAgent, jid: str, timeout: Any = _DEFAULT):
        self.gateway = gateway
        self.jid = jid
        self.timeout = timeout

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        kwargs = {} if self.timeout is _DEFAULT else {"timeout": self.timeout}
        try:
            answer = await self.gateway.ask(self.jid, context.get_user_input(), context.context_id, **kwargs)
            if answer is None:
                wait = self.gateway.timeout if self.timeout is _DEFAULT else self.timeout
                answer = f"Error: {self.jid} did not answer within {wait} seconds"
        except Exception as e:
            logger.warning("A2A request to %s failed: %s", self.jid, e)
            answer = f"Error: {e}"
        await event_queue.enqueue_event(new_text_message(answer, context_id=context.context_id))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError()


class A2AServer:
    """
    A SPADE agent served as an A2A agent, through a gateway agent.

    Its card is at ``<url>/.well-known/agent-card.json`` and its JSON-RPC endpoint at
    ``<url>``. An A2A context is one conversation with the agent. The server runs in
    the event loop of the agents (with uvicorn), from :meth:`start` to :meth:`stop`.

    Example:
        ```python
        gateway = GatewayAgent("gateway@localhost", "pwd")
        await gateway.start()
        server = A2AServer(gateway, "assistant@localhost", port=9999)
        await server.start()   # http://127.0.0.1:9999/
        ```
    """

    def __init__(
        self,
        gateway: GatewayAgent,
        jid: str,
        host: str = "127.0.0.1",
        port: int = 8000,
        url: Optional[str] = None,
        card: Optional[AgentCard] = None,
        timeout: Any = _DEFAULT,
        version: str = __version__,
    ):
        """
        Args:
            gateway: The gateway that asks the agent.
            jid: The JID of the agent served.
            host: The host to listen on.
            port: The port to listen on.
            url: The public URL of the server (default: ``http://<host>:<port>/``).
            card: The card of the agent (default: its card in the directory, if any).
            timeout: Seconds to wait for an answer (default: the one of the gateway).
            version: The version of the agent in its A2A card.
        """
        self.gateway = gateway
        self.jid = str(jid)
        self.host = host
        self.port = port
        self.url = url or f"http://{host}:{port}/"
        self.card = card
        self.timeout = timeout
        self.version = version
        self.a2a_card: Optional[A2ACard] = None
        self._server: Optional[uvicorn.Server] = None
        self._task: Optional[asyncio.Task] = None

    async def _agent_card(self) -> AgentCard:
        if self.card is not None:
            return self.card
        try:
            card = await self.gateway.get_card(self.jid)
        except Exception as e:
            logger.info("No card of %s in the directory: %s", self.jid, e)
            card = None
        return card or AgentCard(jid=self.jid)

    async def app(self) -> Starlette:
        """The ASGI application of the server (to serve it in another way)."""
        self.a2a_card = to_a2a_card(await self._agent_card(), self.url, self.version)
        handler = DefaultRequestHandler(
            agent_executor=SpadeAgentExecutor(self.gateway, self.jid, self.timeout),
            task_store=InMemoryTaskStore(),
            agent_card=self.a2a_card,
        )
        return Starlette(routes=create_agent_card_routes(self.a2a_card) + create_jsonrpc_routes(handler, rpc_url="/"))

    async def start(self) -> None:
        """Start serving (returns when the server is listening)."""
        if self._task is not None:
            raise RuntimeError("The A2A server is already running")
        config = uvicorn.Config(await self.app(), host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._task = asyncio.create_task(self._serve(self._server))
        while not self._server.started:
            if self._task.done():
                error = self._task.exception() if not self._task.cancelled() else None
                self._server, self._task = None, None
                raise RuntimeError(f"The A2A server could not start on {self.host}:{self.port}") from error
            await asyncio.sleep(0.02)
        logger.info("A2A server of %s at %s", self.jid, self.url)

    @staticmethod
    async def _serve(server: "uvicorn.Server") -> None:
        try:
            await server.serve()
        except SystemExit as e:  # uvicorn exits when it cannot start (e.g. the port is in use)
            raise RuntimeError(f"uvicorn exited with code {e.code}") from None

    async def stop(self) -> None:
        """Stop serving."""
        if self._server is None or self._task is None:
            return
        self._server.should_exit = True
        try:
            await self._task
        except Exception as e:
            logger.warning("A2A server of %s stopped with an error: %s", self.jid, e)
        self._server, self._task = None, None

    async def __aenter__(self) -> "A2AServer":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.stop()


async def serve_agent_a2a(
    jid: str,
    password: str,
    agent: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    url: Optional[str] = None,
    timeout: Optional[float] = None,
    **agent_kwargs: Any,
) -> None:
    """
    Start a gateway agent and serve a SPADE agent as an A2A agent until it is cancelled.

    This is what ``spade-llm a2a-serve`` runs.

    Args:
        jid: The JID of the gateway agent.
        password: Its password.
        agent: The JID of the agent served.
        host: The host to listen on.
        port: The port to listen on.
        url: The public URL of the server.
        timeout: Seconds to wait for an answer (default: 120).
        **agent_kwargs: Other arguments of the gateway agent (``xmpp_port`` is its
            XMPP port, to not clash with the HTTP port).
    """
    xmpp_port = agent_kwargs.pop("xmpp_port", None)
    if xmpp_port is not None:
        agent_kwargs["port"] = xmpp_port
    gateway = GatewayAgent(jid, password, **({"timeout": timeout} if timeout is not None else {}), **agent_kwargs)
    await gateway.start()
    server = A2AServer(gateway, agent, host=host, port=port, url=url)
    try:
        await server.start()
        await server._task  # until uvicorn stops (Ctrl+C) or the task is cancelled
    finally:
        await server.stop()
        await gateway.stop()

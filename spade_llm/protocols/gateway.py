"""A SPADE agent that asks other agents on behalf of clients outside XMPP."""

import logging
from typing import Any, List, Optional

from spade.agent import Agent

from ..multiagent.directory import AgentCard, AgentDirectory
from ..multiagent.requests import (
    DEFAULT_REQUEST_TIMEOUT,
    ReplyReceiver,
    ReplyTemplate,
    RequestTracker,
    request_thread,
    send_request,
)

logger = logging.getLogger("spade_llm.protocols")

_DEFAULT = object()


class GatewayAgent(Agent):
    """
    The bridge between XMPP agents and clients that do not speak XMPP (MCP, A2A).

    It is a SPADE agent with its own XMPP account: a request of a client becomes a
    message to an agent, and the reply of that agent is the answer of the request.
    The requests of one client conversation to the same agent share a thread, so
    the agent keeps the context. Any SPADE agent that answers in the thread of the
    message can be asked (an ``LLMAgent`` does), also several at the same time.

    Example:
        ```python
        gateway = GatewayAgent("gateway@localhost", "pwd")
        await gateway.start()
        answer = await gateway.ask("assistant@localhost", "Hello", conversation_id="c1")
        ```
    """

    def __init__(
        self,
        jid: str,
        password: str,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        **kwargs: Any,
    ):
        """
        Args:
            jid: The JID of the gateway.
            password: Its password.
            timeout: Default seconds to wait for an answer (``None`` waits forever).
            **kwargs: Other arguments of ``spade.agent.Agent`` (e.g. ``port``).
        """
        super().__init__(jid, password, **kwargs)
        self.timeout = timeout
        self.requests = RequestTracker()
        self.directory: Optional[AgentDirectory] = None
        self._receiver: Optional[ReplyReceiver] = None

    async def setup(self) -> None:
        self._receiver = ReplyReceiver(self.requests)
        self.add_behaviour(self._receiver, ReplyTemplate(self.requests))

    async def ask(
        self,
        to: str,
        body: str,
        conversation_id: Optional[str] = None,
        timeout: Any = _DEFAULT,
    ) -> Optional[str]:
        """
        Send a message to an agent and wait for its answer.

        Args:
            to: The JID of the agent.
            body: The text of the request.
            conversation_id: The conversation of the client: its requests to the same
                agent share a thread, so the agent keeps the context. ``None``: a new one.
            timeout: Seconds to wait (default: the one of the gateway).

        Returns:
            The text of the answer, or ``None`` if it did not arrive in time.
        """
        if self._receiver is None or not self.is_alive():
            raise RuntimeError("The gateway is not running: start it first")
        reply = await send_request(
            self.requests,
            self._receiver.send,
            str(to),
            body,
            request_thread(conversation_id, str(to)),
            self.timeout if timeout is _DEFAULT else timeout,
        )
        return None if reply is None else (reply.body or "")

    def _directory(self) -> AgentDirectory:
        if self.directory is None:
            self.directory = AgentDirectory(self)
        return self.directory

    async def find_agents(self, query: Optional[str] = None, skill: Optional[str] = None) -> List[AgentCard]:
        """The agents of the directory that match a search (see ``AgentCard.matches``)."""
        return await self._directory().find(query, skill)

    async def get_card(self, jid: str) -> Optional[AgentCard]:
        """The card of an agent in the directory (``None``: it has not published one)."""
        return await self._directory().get(jid)

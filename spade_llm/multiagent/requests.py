"""Requests to other agents: send a message and wait for its reply, without polling."""

import asyncio
import logging
import uuid
from collections import OrderedDict, deque
from typing import Any, Awaitable, Callable, Deque, Dict, Optional, Tuple

from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import BaseTemplate

from ..tracing import inject_trace_context
from .handoff import HANDOFF_FROM, get_handoff_metadata

logger = logging.getLogger("spade_llm.multiagent")

#: Default number of seconds a request waits for its reply
DEFAULT_REQUEST_TIMEOUT = 120.0

# Threads used by requests that are remembered, so late replies are recognised
_KNOWN_THREADS = 10_000


def bare_jid(jid: Any) -> str:
    """The bare JID (without resource), in lower case."""
    return str(jid or "").split("/", 1)[0].lower()


def request_thread(conversation_id: Optional[str], to: str) -> str:
    """
    The thread of the requests to an agent.

    The requests of one conversation to the same agent share a thread, so that agent
    keeps the context of what it was asked before; without a conversation, each
    request has its own thread.
    """
    if conversation_id:
        return f"{conversation_id}:{bare_jid(to)}"
    return f"request-{uuid.uuid4().hex[:12]}"


class RequestTracker:
    """
    The requests of an agent waiting for their replies.

    A reply is a message from the agent asked, in the thread of the request (an
    ``LLMAgent`` answers in the thread of the message it answers; other SPADE agents
    do so with ``msg.make_reply()``). The replies of a thread are matched in order.
    Replies that arrive after the request gave up are recognised too, so they are
    not taken as new messages (which could start an endless exchange between agents).
    If the agent asked transferred the conversation to another one (a handoff), the
    reply of that one (with the ``handoff_from`` metadata) is the reply.
    """

    def __init__(self) -> None:
        self._pending: Dict[str, Deque[Tuple[str, "asyncio.Future[Message]"]]] = {}
        self._known: "OrderedDict[Tuple[str, str], None]" = OrderedDict()

    def expect(self, thread: str, sender: str) -> "asyncio.Future[Message]":
        """A future that gets the next reply of ``sender`` in ``thread``."""
        future: "asyncio.Future[Message]" = asyncio.get_running_loop().create_future()
        key = (thread, bare_jid(sender))
        self._pending.setdefault(thread, deque()).append((key[1], future))
        self._known[key] = None
        self._known.move_to_end(key)
        while len(self._known) > _KNOWN_THREADS:
            self._known.popitem(last=False)
        return future

    def discard(self, thread: str, future: "asyncio.Future[Message]") -> None:
        """Stop waiting (the request gave up)."""
        waiting = self._pending.get(thread)
        if not waiting:
            return
        for entry in list(waiting):
            if entry[1] is future:
                waiting.remove(entry)
        if not waiting:
            del self._pending[thread]

    def is_reply(self, msg: Message) -> bool:
        """Whether a message is the reply (or a late reply) to a request of this agent."""
        return self._replier(msg) is not None

    def _replier(self, msg: Message) -> Optional[str]:
        """The agent asked whose reply is ``msg`` (``None``: it is not a reply)."""
        if not msg.thread or msg.get_metadata("message_type") == "llm_stream":
            return None
        for sender in (bare_jid(msg.sender), bare_jid(get_handoff_metadata(msg, HANDOFF_FROM))):
            if sender and (msg.thread, sender) in self._known:
                return sender
        return None

    def resolve(self, msg: Message) -> bool:
        """
        Give a reply to its request.

        Returns:
            Whether the message was a reply (also a late one, which is dropped).
        """
        sender = self._replier(msg)
        if sender is None:
            return False
        waiting = self._pending.get(msg.thread)
        for entry in list(waiting or ()):
            if entry[0] == sender and not entry[1].done():
                waiting.remove(entry)
                if not waiting:
                    del self._pending[msg.thread]
                entry[1].set_result(msg)
                return True
        logger.info("Late reply from %s in thread %s: dropped", sender, msg.thread)
        return True

    def pending_count(self) -> int:
        """The number of requests waiting for a reply."""
        return sum(len(waiting) for waiting in self._pending.values())


class ReplyTemplate(BaseTemplate):
    """Matches the replies to the requests of a tracker (whatever their metadata)."""

    def __init__(self, tracker: RequestTracker):
        self.tracker = tracker

    def match(self, message: Message) -> bool:
        return self.tracker.is_reply(message)


class ReplyReceiver(CyclicBehaviour):
    """
    Receives the replies to the requests of a tracker (added with a :class:`ReplyTemplate`).

    The replies are received by a behaviour of their own, so a request can wait for
    its reply while the behaviour that made it is busy (it is waiting for it).
    """

    def __init__(self, tracker: RequestTracker):
        super().__init__()
        self.tracker = tracker

    async def run(self) -> None:
        msg = await self.receive(timeout=10)
        if msg is not None:
            self.tracker.resolve(msg)


async def send_request(
    tracker: RequestTracker,
    send: Callable[[Message], Awaitable[None]],
    to: str,
    body: str,
    thread: str,
    timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[Message]:
    """
    Send a message to an agent and wait for its reply.

    Args:
        tracker: The requests of the agent that asks.
        send: Sends a message (e.g. ``behaviour.send``).
        to: The JID of the agent asked.
        body: The text of the request.
        thread: The thread of the request (see :func:`request_thread`).
        timeout: Seconds to wait for the reply (``None`` waits forever).
        metadata: Extra metadata of the message (``message_type`` is ``"llm"``).

    Returns:
        The reply, or ``None`` if it did not arrive in time.
    """
    msg = Message(to=str(to), body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    msg.set_metadata("performative", "request")
    for key, value in (metadata or {}).items():
        msg.set_metadata(key, str(value))
    inject_trace_context(msg)

    future = tracker.expect(thread, to)
    try:
        await send(msg)
        return await asyncio.wait_for(asyncio.shield(future), timeout)
    except asyncio.TimeoutError:
        logger.warning("No reply from %s in %ss (thread %s)", to, timeout, thread)
        return None
    finally:
        tracker.discard(thread, future)

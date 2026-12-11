"""State of the conversations of an LLMBehaviour: lifecycle, locks, usage, persistence."""

import asyncio
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, Optional, Tuple

from ..context import ContextManager
from ..events import Publisher, no_publish
from ..persistence import ConversationStore
from ..usage import Usage

logger = logging.getLogger("spade_llm.behaviour")


class ConversationState:
    """Represents the state of a conversation or task."""

    ACTIVE = "active"
    COMPLETED = "completed"
    ERROR = "error"
    TIMEOUT = "timeout"
    MAX_INTERACTIONS_REACHED = "max_interactions_reached"
    INTERRUPTED = "interrupted"
    HANDED_OFF = "handed_off"


def new_conversation_record(interaction_count: int = 0) -> Dict[str, Any]:
    """The lifecycle record of a conversation that starts now."""
    now = time.time()
    return {
        "state": ConversationState.ACTIVE,
        "interaction_count": interaction_count,
        "start_time": now,
        "last_activity": now,
    }


class ConversationManager:
    """
    Everything a behaviour keeps per conversation.

    - ``states``: the lifecycle record (state, number of interactions, times...)
    - ``data``: the state shared by hooks and tools (``CallbackContext.state``)
    - ``usage``: the tokens and cost of its LLM calls (and ``total_usage`` of all of them)

    It also processes the messages of a conversation one at a time (a lock per
    conversation), loads and saves conversations in a :class:`ConversationStore`,
    and keeps at most ``max_conversations`` in memory (the least recently used are
    forgotten).
    """

    def __init__(
        self,
        context: ContextManager,
        store: Optional[ConversationStore] = None,
        max_conversations: Optional[int] = None,
        on_end: Optional[Callable[[str, str], None]] = None,
        publish: Publisher = no_publish,
    ):
        self.context = context
        #: Publishes the ``llm.conversation`` events (see :mod:`spade_llm.events`)
        self.publish = publish
        self.store = store
        self.max_conversations = max_conversations
        self.on_end = on_end

        self.states: Dict[str, Dict[str, Any]] = {}
        self.data: Dict[str, Dict[str, Any]] = {}
        self.usage: Dict[str, Usage] = {}
        self.total_usage = Usage()

        self._locks: Dict[str, Tuple[asyncio.Lock, int]] = {}
        self._recent: "OrderedDict[str, None]" = OrderedDict()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, conversation_id: str) -> Dict[str, Any]:
        """The record of a conversation, created if it is new."""
        if conversation_id not in self.states:
            self.states[conversation_id] = new_conversation_record()
            self.publish("llm.conversation", conversation=conversation_id, state=ConversationState.ACTIVE, new=True)
        return self.states[conversation_id]

    def end(self, conversation_id: str, reason: str, detail: Optional[str] = None) -> None:
        """
        End a conversation (its state becomes ``reason``) and call ``on_end``.

        Args:
            conversation_id: The conversation.
            reason: Its new state (a :class:`ConversationState`).
            detail: Why, for the ``llm.conversation`` event (e.g. the error).
        """
        if conversation_id not in self.states:
            return
        self.states[conversation_id]["state"] = reason
        self.publish("llm.conversation", conversation=conversation_id, state=reason, detail=detail)
        if self.on_end:
            self.on_end(conversation_id, reason)
        logger.info(f"Conversation {conversation_id} ended: {reason}")

    def reopen(self, conversation_id: str) -> None:
        """A conversation that ended with an error or a timeout goes on (its count of interactions is kept)."""
        conversation = self.states.get(conversation_id)
        if conversation is None:
            return
        logger.info(f"Conversation {conversation_id} goes on after ending with: {conversation['state']}")
        previous = conversation["state"]
        conversation["state"] = ConversationState.ACTIVE
        self.publish(
            "llm.conversation", conversation=conversation_id, state=ConversationState.ACTIVE, previous=previous
        )

    def reset(self, conversation_id: str) -> bool:
        """Start a known conversation again, so it can continue beyond its limits."""
        if conversation_id not in self.states:
            return False
        self.states[conversation_id] = new_conversation_record()
        self.publish("llm.conversation", conversation=conversation_id, state=ConversationState.ACTIVE, reset=True)
        return True

    def mark_interrupted(self, conversation_id: str, interrupt_id: str) -> None:
        """The conversation waits for the answer to an interrupt."""
        conversation = self.states.setdefault(conversation_id, {"interaction_count": 0, "start_time": time.time()})
        conversation["state"] = ConversationState.INTERRUPTED
        conversation["interrupt_id"] = interrupt_id
        conversation["last_activity"] = time.time()

    def mark_resumed(self, conversation_id: str) -> None:
        """The interrupt of the conversation was answered: it is active again."""
        conversation = self.states.setdefault(conversation_id, {"interaction_count": 1, "start_time": time.time()})
        conversation["state"] = ConversationState.ACTIVE
        conversation.pop("interrupt_id", None)
        conversation["last_activity"] = time.time()

    def get_data(self, conversation_id: str) -> Dict[str, Any]:
        """The state shared by hooks and tools in a conversation."""
        return self.data.setdefault(conversation_id, {})

    # ------------------------------------------------------------------
    # Usage
    # ------------------------------------------------------------------

    def record_usage(self, conversation_id: str, usage: Dict[str, Any], cost: Optional[float]) -> None:
        """Add the tokens and cost of an LLM call."""
        self.usage.setdefault(conversation_id, Usage()).add(usage, cost)
        self.total_usage.add(usage, cost)

    def get_usage(self, conversation_id: Optional[str] = None) -> Usage:
        """A copy of the usage of a conversation, or of all of them (``None``)."""
        usage = self.total_usage if conversation_id is None else self.usage.get(conversation_id, Usage())
        return Usage(**usage.to_dict())

    # ------------------------------------------------------------------
    # Processing scope: lock, load, save and eviction
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def scope(self, conversation_id: str) -> AsyncIterator[None]:
        """
        Process a message of a conversation: wait for the previous ones (asyncio
        locks are fair), load the conversation from the store, save it afterwards,
        and evict old conversations when it is done.
        """
        lock, users = self._locks.get(conversation_id, (None, 0))
        if lock is None:
            lock = asyncio.Lock()
        self._locks[conversation_id] = (lock, users + 1)
        try:
            async with lock:
                await self.load(conversation_id)
                try:
                    yield
                finally:
                    self.touch(conversation_id)
                    await self.save(conversation_id)
        finally:
            lock, users = self._locks[conversation_id]
            if users > 1:
                self._locks[conversation_id] = (lock, users - 1)
            else:
                del self._locks[conversation_id]
            self.evict()

    def is_busy(self, conversation_id: str) -> bool:
        """Whether a message of the conversation is being processed (or waiting to be)."""
        return conversation_id in self._locks

    def has_busy(self) -> bool:
        """Whether a message of any conversation is being processed."""
        return bool(self._locks)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def snapshot(self, conversation_id: str) -> Dict[str, Any]:
        """Everything about a conversation that is saved in the store."""
        exported = self.context.export_conversation(conversation_id)
        usage = self.usage.get(conversation_id)
        return {
            "version": 1,
            "messages": exported["messages"],
            "metadata": exported["metadata"],
            "conversation": self.states.get(conversation_id),
            "state": self.data.get(conversation_id, {}),
            "usage": usage.to_dict() if usage else None,
        }

    def restore(self, conversation_id: str, data: Dict[str, Any]) -> None:
        """Put a saved conversation back in memory."""
        self.context.import_conversation(conversation_id, data)
        if data.get("conversation"):
            self.states[conversation_id] = dict(data["conversation"])
        self.data[conversation_id] = dict(data.get("state") or {})
        if data.get("usage"):
            self.usage[conversation_id] = Usage.from_dict(data["usage"])

    async def load(self, conversation_id: str) -> None:
        """Load a conversation from the store if it is not in memory."""
        if self.store is None or self.in_memory(conversation_id):
            return
        try:
            data = await self.store.load(conversation_id)
        except Exception:
            logger.exception("Could not load conversation %s from the store", conversation_id)
            return
        if data:
            self.restore(conversation_id, data)
            logger.info("Conversation %s loaded from the store", conversation_id)

    async def save(self, conversation_id: str) -> None:
        """Save a conversation in the store (a checkpoint after each message)."""
        if self.store is None or not self.in_memory(conversation_id):
            return
        try:
            await self.store.save(conversation_id, self.snapshot(conversation_id))
        except Exception:
            logger.exception("Could not save conversation %s in the store", conversation_id)

    def in_memory(self, conversation_id: str) -> bool:
        return conversation_id in self.states or self.context.has_conversation(conversation_id)

    # ------------------------------------------------------------------
    # Memory limit
    # ------------------------------------------------------------------

    def touch(self, conversation_id: str) -> None:
        """Mark a conversation as the most recently used."""
        self._recent[conversation_id] = None
        self._recent.move_to_end(conversation_id)

    def recent(self) -> list:
        """The conversations in memory, from the least to the most recently used."""
        return list(self._recent)

    def can_evict(self, conversation_id: str) -> bool:
        if self.is_busy(conversation_id):
            return False
        # Without a store an interrupted conversation could not be resumed
        state = self.states.get(conversation_id, {}).get("state")
        return self.store is not None or state != ConversationState.INTERRUPTED

    def evict(self) -> None:
        """Forget the least recently used conversations beyond ``max_conversations``."""
        if not self.max_conversations:
            return
        excess = len(self._recent) - self.max_conversations
        for conversation_id in list(self._recent):
            if excess <= 0:
                break
            if not self.can_evict(conversation_id):
                continue
            self.forget(conversation_id)
            excess -= 1

    def forget(self, conversation_id: str) -> None:
        """Remove a conversation from memory (the total usage keeps its tokens)."""
        self.context.forget_conversation(conversation_id)
        self.states.pop(conversation_id, None)
        self.data.pop(conversation_id, None)
        self.usage.pop(conversation_id, None)
        self._recent.pop(conversation_id, None)
        logger.debug("Conversation %s removed from memory", conversation_id)

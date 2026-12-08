"""Conversation stores: where an agent saves its conversations."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


def dumps(data: Any) -> str:
    """JSON for stored data (values JSON does not know are saved as strings)."""
    return json.dumps(data, ensure_ascii=False, default=str)


def loads(text: Optional[str]) -> Optional[Any]:
    return None if text is None else json.loads(text)


class ConversationStore(ABC):
    """
    Saves the conversations of an agent so that they survive a restart.

    The agent saves a snapshot of a conversation (its messages, state, usage and
    limits) after processing each message, and loads it when a message of a
    conversation that is not in memory arrives. Pending interrupts are saved too,
    so a conversation waiting for a human answer can be resumed after a restart.

    Several agents can share a store: each one uses its own ``namespace`` (by
    default, ``LLMAgent`` sets it to its JID).

    Implementations: :class:`InMemoryConversationStore`,
    :class:`SQLiteConversationStore`, :class:`RedisConversationStore`.
    """

    def __init__(self, namespace: Optional[str] = None):
        #: Key prefix separating the conversations of different agents
        self.namespace = namespace

    @property
    def _ns(self) -> str:
        return self.namespace or "default"

    @abstractmethod
    async def load(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """The saved snapshot of a conversation, or ``None``."""

    @abstractmethod
    async def save(self, conversation_id: str, data: Dict[str, Any]) -> None:
        """Save (replace) the snapshot of a conversation."""

    @abstractmethod
    async def delete(self, conversation_id: str) -> None:
        """Delete a conversation."""

    @abstractmethod
    async def list_conversations(self) -> List[str]:
        """Ids of the saved conversations."""

    @abstractmethod
    async def save_interrupt(self, interrupt: Dict[str, Any]) -> None:
        """Save a pending interrupt (a dict with at least ``interrupt_id``)."""

    @abstractmethod
    async def delete_interrupt(self, interrupt_id: str) -> None:
        """Delete a pending interrupt (it was answered)."""

    @abstractmethod
    async def load_interrupts(self) -> List[Dict[str, Any]]:
        """The pending interrupts."""

    async def close(self) -> None:
        """Release connections. The store can still be used afterwards (it reconnects)."""

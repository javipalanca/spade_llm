"""In-memory conversation store (lost when the process ends)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .base import ConversationStore, dumps, loads


class InMemoryConversationStore(ConversationStore):
    """
    Keeps the snapshots in a dict of this process.

    Useful for tests and to share conversations between agents of the same
    process. Data is stored as JSON, as the other stores do, so it behaves the
    same (snapshots are copies, non-JSON values become strings).
    """

    def __init__(self, namespace: Optional[str] = None):
        super().__init__(namespace)
        self._conversations: Dict[Tuple[str, str], str] = {}
        self._interrupts: Dict[Tuple[str, str], str] = {}

    async def load(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        return loads(self._conversations.get((self._ns, conversation_id)))

    async def save(self, conversation_id: str, data: Dict[str, Any]) -> None:
        self._conversations[(self._ns, conversation_id)] = dumps(data)

    async def delete(self, conversation_id: str) -> None:
        self._conversations.pop((self._ns, conversation_id), None)

    async def list_conversations(self) -> List[str]:
        return [cid for ns, cid in self._conversations if ns == self._ns]

    async def save_interrupt(self, interrupt: Dict[str, Any]) -> None:
        self._interrupts[(self._ns, interrupt["interrupt_id"])] = dumps(interrupt)

    async def delete_interrupt(self, interrupt_id: str) -> None:
        self._interrupts.pop((self._ns, interrupt_id), None)

    async def load_interrupts(self) -> List[Dict[str, Any]]:
        return [loads(data) for (ns, _), data in self._interrupts.items() if ns == self._ns]

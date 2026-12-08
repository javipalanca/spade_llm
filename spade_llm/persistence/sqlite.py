"""SQLite conversation store."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, List, Optional

import aiosqlite

from .base import ConversationStore, dumps, loads

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    namespace TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    data TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (namespace, conversation_id)
);
CREATE TABLE IF NOT EXISTS interrupts (
    namespace TEXT NOT NULL,
    interrupt_id TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (namespace, interrupt_id)
);
"""


class SQLiteConversationStore(ConversationStore):
    """
    Saves conversations in a SQLite database file.

    Example:
        ```python
        store = SQLiteConversationStore("conversations.db")
        agent = LLMAgent(..., conversation_store=store)
        ```

    Args:
        path: Database file (created if needed). Several agents can share it.
        namespace: Key prefix (``LLMAgent`` sets its JID if not given).
    """

    def __init__(self, path: str = "spade_llm_conversations.db", namespace: Optional[str] = None):
        super().__init__(namespace)
        self.path = path
        self._db: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()

    async def _connection(self) -> aiosqlite.Connection:
        if self._db is None:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            db = await aiosqlite.connect(self.path)
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executescript(_SCHEMA)
            await db.commit()
            self._db = db
        return self._db

    async def _execute(self, sql: str, params: tuple = (), fetch: bool = False) -> List[Any]:
        async with self._lock:
            db = await self._connection()
            async with db.execute(sql, params) as cursor:
                rows = await cursor.fetchall() if fetch else []
            if not fetch:
                await db.commit()
            return list(rows)

    async def load(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        rows = await self._execute(
            "SELECT data FROM conversations WHERE namespace = ? AND conversation_id = ?",
            (self._ns, conversation_id),
            fetch=True,
        )
        return loads(rows[0][0]) if rows else None

    async def save(self, conversation_id: str, data: Dict[str, Any]) -> None:
        await self._execute(
            "INSERT INTO conversations (namespace, conversation_id, data, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(namespace, conversation_id) DO UPDATE SET data = excluded.data, "
            "updated_at = excluded.updated_at",
            (self._ns, conversation_id, dumps(data), time.time()),
        )

    async def delete(self, conversation_id: str) -> None:
        await self._execute(
            "DELETE FROM conversations WHERE namespace = ? AND conversation_id = ?", (self._ns, conversation_id)
        )

    async def list_conversations(self) -> List[str]:
        rows = await self._execute(
            "SELECT conversation_id FROM conversations WHERE namespace = ? ORDER BY updated_at",
            (self._ns,),
            fetch=True,
        )
        return [row[0] for row in rows]

    async def save_interrupt(self, interrupt: Dict[str, Any]) -> None:
        await self._execute(
            "INSERT OR REPLACE INTO interrupts (namespace, interrupt_id, data) VALUES (?, ?, ?)",
            (self._ns, interrupt["interrupt_id"], dumps(interrupt)),
        )

    async def delete_interrupt(self, interrupt_id: str) -> None:
        await self._execute("DELETE FROM interrupts WHERE namespace = ? AND interrupt_id = ?", (self._ns, interrupt_id))

    async def load_interrupts(self) -> List[Dict[str, Any]]:
        rows = await self._execute("SELECT data FROM interrupts WHERE namespace = ?", (self._ns,), fetch=True)
        return [loads(row[0]) for row in rows]

    async def close(self) -> None:
        async with self._lock:
            if self._db is not None:
                await self._db.close()
                self._db = None

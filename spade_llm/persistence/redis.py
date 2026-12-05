"""Redis conversation store (``pip install spade_llm[redis]``)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import ConversationStore, dumps, loads


class RedisConversationStore(ConversationStore):
    """
    Saves conversations in Redis, so agents on several machines can share them.

    Example:
        ```python
        store = RedisConversationStore("redis://localhost:6379/0", ttl=7 * 24 * 3600)
        agent = LLMAgent(..., conversation_store=store)
        ```

    Args:
        url: Redis URL (ignored if ``client`` is given).
        namespace: Key prefix (``LLMAgent`` sets its JID if not given).
        ttl: Seconds a conversation is kept after its last message (``None``: forever).
        prefix: Prefix of all the keys.
        client: An existing ``redis.asyncio.Redis`` client.
    """

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        namespace: Optional[str] = None,
        ttl: Optional[int] = None,
        prefix: str = "spade_llm",
        client: Optional[Any] = None,
    ):
        super().__init__(namespace)
        self.url = url
        self.ttl = ttl
        self.prefix = prefix
        self._client = client
        self._own_client = client is None

    def _redis(self) -> Any:
        if self._client is None:
            try:
                import redis.asyncio as aioredis
            except ImportError as e:  # pragma: no cover
                raise ImportError("RedisConversationStore needs redis: pip install spade_llm[redis]") from e
            self._client = aioredis.Redis.from_url(self.url, decode_responses=True)
        return self._client

    def _key(self, kind: str, item: str = "") -> str:
        key = f"{self.prefix}:{self._ns}:{kind}"
        return f"{key}:{item}" if item else key

    async def load(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        data = await self._redis().get(self._key("conversation", conversation_id))
        if isinstance(data, bytes):
            data = data.decode()
        return loads(data)

    async def save(self, conversation_id: str, data: Dict[str, Any]) -> None:
        redis = self._redis()
        await redis.set(self._key("conversation", conversation_id), dumps(data), ex=self.ttl)
        await redis.sadd(self._key("conversations"), conversation_id)

    async def delete(self, conversation_id: str) -> None:
        redis = self._redis()
        await redis.delete(self._key("conversation", conversation_id))
        await redis.srem(self._key("conversations"), conversation_id)

    async def list_conversations(self) -> List[str]:
        redis = self._redis()
        ids = []
        for cid in await redis.smembers(self._key("conversations")):
            cid = cid.decode() if isinstance(cid, bytes) else cid
            if await redis.exists(self._key("conversation", cid)):
                ids.append(cid)
            else:  # expired
                await redis.srem(self._key("conversations"), cid)
        return sorted(ids)

    async def save_interrupt(self, interrupt: Dict[str, Any]) -> None:
        await self._redis().hset(self._key("interrupts"), interrupt["interrupt_id"], dumps(interrupt))

    async def delete_interrupt(self, interrupt_id: str) -> None:
        await self._redis().hdel(self._key("interrupts"), interrupt_id)

    async def load_interrupts(self) -> List[Dict[str, Any]]:
        values = await self._redis().hvals(self._key("interrupts"))
        return [loads(v.decode() if isinstance(v, bytes) else v) for v in values]

    async def close(self) -> None:
        if self._client is not None and self._own_client:
            await self._client.aclose()
            self._client = None

"""
Agent cards and the directory of agents, in the PubSub service of the XMPP server.

Each agent publishes its card (name, description, skills, tools) in its own PubSub
node, ``spade_llm.agents.<jid>``; the directory lists those nodes. Reading a node
needs a subscription in some servers, so the directory subscribes to the nodes it
reads, and keeps the cards up to date with the notifications of new versions.
"""

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("spade_llm.multiagent")

#: Prefix of the PubSub nodes of the cards
NODE_PREFIX = "spade_llm.agents."
#: ID of the item of a node that is the card
CARD_ITEM = "card"


@dataclass
class AgentCard:
    """
    What an agent does, published so that other agents can find it.

    Attributes:
        jid: The bare JID of the agent.
        name: A short name.
        description: What the agent does.
        skills: Keywords of what it can do (e.g. ``["translation", "spanish"]``).
        tools: The tools of the agent: ``{"name": ..., "description": ...}``.
        metadata: Anything else (e.g. the URL of its A2A endpoint).
    """

    jid: str
    name: str = ""
    description: str = ""
    skills: List[str] = field(default_factory=list)
    tools: List[Dict[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.jid = str(self.jid).split("/", 1)[0]
        if not self.name:
            self.name = self.jid.split("@", 1)[0]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "AgentCard":
        data = json.loads(text)
        fields = {k: data[k] for k in ("jid", "name", "description", "skills", "tools", "metadata") if k in data}
        return cls(**fields)

    def matches(self, query: Optional[str] = None, skill: Optional[str] = None) -> bool:
        """
        Whether the card matches a search.

        Args:
            query: Words that must all appear (in any case) in the JID, name,
                description, skills or tools.
            skill: A skill the agent must have (in any case).
        """
        if skill and skill.lower() not in (s.lower() for s in self.skills):
            return False
        if query:
            text = " ".join(
                [self.jid, self.name, self.description, *self.skills]
                + [f"{t.get('name', '')} {t.get('description', '')}" for t in self.tools]
            ).lower()
            return all(word in text for word in query.lower().split())
        return True

    def summary(self) -> str:
        """The card in one line, for an LLM."""
        parts = [f"{self.jid} ({self.name})"]
        if self.description:
            parts.append(self.description)
        if self.skills:
            parts.append("skills: " + ", ".join(self.skills))
        return " - ".join(parts)


class AgentDirectory:
    """
    The directory of agents of an XMPP server, in its PubSub service.

    Example:
        ```python
        directory = AgentDirectory(agent)            # once the agent is started
        await directory.publish(AgentCard(agent.jid, description="Translates texts"))
        cards = await directory.find("translate")
        ```

    An ``LLMAgent`` with ``directory=True`` publishes its card when it starts and
    removes it when it stops (``agent.directory``).
    """

    def __init__(
        self,
        agent: Any,
        service: Optional[str] = None,
        node_prefix: str = NODE_PREFIX,
        cache_seconds: float = 5.0,
    ):
        """
        Args:
            agent: The agent that uses the directory (it must be started).
            service: The JID of the PubSub service (default: ``pubsub.<domain of the agent>``).
            node_prefix: Prefix of the nodes of the cards.
            cache_seconds: For how long the list of agents is reused before asking the
                server again (the cards themselves are updated when they change).
        """
        self.agent = agent
        self.service = service or f"pubsub.{agent.jid.domain}"
        self.node_prefix = node_prefix
        self.cache_seconds = cache_seconds
        self._pubsub: Any = None
        self._cards: Dict[str, AgentCard] = {}  # node -> card
        self._subscribed: set = set()
        self._listed_at: Optional[float] = None
        self._lock = asyncio.Lock()

    @property
    def pubsub(self) -> Any:
        """The PubSub operations (``spade_pubsub``) on the connection of the agent."""
        if self._pubsub is None:
            from spade_pubsub import PubSubMixin

            existing = getattr(self.agent, "pubsub", None)
            self._pubsub = existing if existing is not None else PubSubMixin.PubSubComponent(self.agent.client)
            self._pubsub.set_on_item_published(self._on_published)
        return self._pubsub

    def node_of(self, jid: Any) -> str:
        """The node of the card of an agent."""
        return f"{self.node_prefix}{str(jid).split('/', 1)[0].lower()}"

    async def publish(self, card: AgentCard) -> bool:
        """Publish (or update) the card of the agent of this directory."""
        node = self.node_of(self.agent.jid.bare)
        await self.pubsub.create(self.service, node)  # an error if it exists already: ignored
        item = await self.pubsub.publish(self.service, node, card.to_json(), item_id=CARD_ITEM)
        if item is None:
            logger.warning("The card of %s could not be published in %s", card.jid, self.service)
            return False
        self._cards[node] = card
        logger.info("Card of %s published in %s", card.jid, self.service)
        return True

    async def remove(self) -> None:
        """Remove the card of the agent of this directory."""
        node = self.node_of(self.agent.jid.bare)
        await self.pubsub.delete(self.service, node)
        self._cards.pop(node, None)

    async def list(self, refresh: bool = False) -> List[AgentCard]:
        """The cards of the agents in the directory."""
        async with self._lock:
            fresh = self._listed_at is not None and time.monotonic() - self._listed_at < self.cache_seconds
            if refresh or not fresh:
                await self._refresh()
            return sorted(self._cards.values(), key=lambda card: card.jid)

    async def find(self, query: Optional[str] = None, skill: Optional[str] = None) -> List[AgentCard]:
        """The cards that match a search (see :meth:`AgentCard.matches`)."""
        return [card for card in await self.list() if card.matches(query, skill)]

    async def get(self, jid: Any) -> Optional[AgentCard]:
        """The card of an agent, if it is in the directory."""
        node = self.node_of(jid)
        if node not in self._cards:
            await self.list(refresh=True)
        return self._cards.get(node)

    async def _refresh(self) -> None:
        nodes = [
            n["node"]
            for n in await self.pubsub.get_nodes(self.service)
            if (n.get("node") or "").startswith(self.node_prefix)
        ]
        own = self.node_of(self.agent.jid.bare)
        cards: Dict[str, AgentCard] = {}
        for node in nodes:
            if node == own and node in self._cards:
                cards[node] = self._cards[node]
                continue
            if node not in self._subscribed and node != own:
                await self.pubsub.subscribe(self.service, node)
                self._subscribed.add(node)
            card = self._card_of_items(await self.pubsub.get_items(self.service, node))
            if card is not None:
                cards[node] = card
        self._cards = cards
        self._listed_at = time.monotonic()

    @staticmethod
    def _card_of_items(items: List[Any]) -> Optional[AgentCard]:
        for item_id, payload in items:
            if item_id == CARD_ITEM and payload is not None and payload.text:
                try:
                    return AgentCard.from_json(payload.text)
                except (ValueError, TypeError) as e:
                    logger.warning("Invalid agent card: %s", e)
        return None

    def _on_published(self, message: Any) -> None:
        """A card was published in a node the agent is subscribed to: update it."""
        try:
            items = message["pubsub_event"]["items"]
            node = items["node"]
            item = items["item"]
            if not node.startswith(self.node_prefix) or item["id"] != CARD_ITEM:
                return
            card = self._card_of_items([(item["id"], item["payload"])])
        except Exception as e:  # a notification of something else
            logger.debug("PubSub notification ignored: %s", e)
            return
        if card is not None:
            self._cards[node] = card

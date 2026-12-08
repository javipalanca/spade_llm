"""Agent cards in the PubSub service, the directory of agents and the discovery tools."""

from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import AsyncMock, patch
from xml.etree.ElementTree import Element

import pytest

from spade_llm import AgentCard, AgentDirectory, LLMAgent, ScriptedProvider, discovery_tools
from spade_llm.multiagent import CARD_ITEM, NODE_PREFIX


class FakeJID(str):
    @property
    def bare(self) -> str:
        return self.split("/", 1)[0]

    @property
    def domain(self) -> str:
        return self.bare.split("@", 1)[1]


class FakePubSub:
    """An in-memory PubSub service shared by several agents."""

    def __init__(self):
        self.nodes: Dict[str, Dict[str, Element]] = {}
        self.subscriptions: List[str] = []
        self.callbacks = []
        self.services = set()

    def payload(self, text: str) -> Element:
        element = Element("{spade.pubsub}payload")
        element.text = text
        return element

    async def create(self, service, node):
        self.services.add(service)
        self.nodes.setdefault(node, {})
        return node

    async def publish(self, service, node, payload, item_id=None):
        self.nodes[node][item_id] = self.payload(payload)
        return item_id

    async def delete(self, service, node):
        self.nodes.pop(node, None)

    async def get_nodes(self, service):
        return [{"jid": service, "node": node, "name": None} for node in self.nodes] + [
            {"jid": service, "node": "other.node", "name": None}
        ]

    async def subscribe(self, service, node):
        self.subscriptions.append(node)
        return "sub"

    async def get_items(self, service, node):
        return list(self.nodes.get(node, {}).items())

    def set_on_item_published(self, callback):
        self.callbacks.append(callback)


def agent_with(pubsub: FakePubSub, jid: str):
    return SimpleNamespace(jid=FakeJID(jid), pubsub=pubsub)


class TestAgentCard:
    def test_json_round_trip(self):
        card = AgentCard("Translator@localhost/res", description="Translates", skills=["es", "en"])

        assert card.jid == "Translator@localhost"
        assert card.name == "Translator"
        assert AgentCard.from_json(card.to_json()) == card
        assert AgentCard.from_json('{"jid": "a@b", "unknown": 1}').jid == "a@b"

    def test_matches(self):
        card = AgentCard(
            "translator@localhost",
            description="Translates Spanish texts",
            skills=["Translation"],
            tools=[{"name": "glossary", "description": "Looks up terms"}],
        )

        assert card.matches()
        assert card.matches("spanish TEXTS")
        assert card.matches("glossary terms")
        assert not card.matches("spanish weather")
        assert card.matches(skill="translation")
        assert not card.matches(skill="weather")

    def test_summary(self):
        card = AgentCard("a@localhost", description="Does things", skills=["x", "y"])
        assert card.summary() == "a@localhost (a) - Does things - skills: x, y"


class TestAgentDirectory:
    @pytest.mark.asyncio
    async def test_publish_list_find_get_and_remove(self):
        pubsub = FakePubSub()
        translator = AgentDirectory(agent_with(pubsub, "translator@localhost"))
        weather = AgentDirectory(agent_with(pubsub, "weather@localhost"))
        assert translator.service == "pubsub.localhost"

        assert await translator.publish(AgentCard("translator@localhost", description="Translates texts"))
        assert await weather.publish(AgentCard("weather@localhost", skills=["forecast"]))
        assert pubsub.nodes[NODE_PREFIX + "translator@localhost"][CARD_ITEM].text

        reader = AgentDirectory(agent_with(pubsub, "assistant@localhost"))
        assert [c.jid for c in await reader.list()] == ["translator@localhost", "weather@localhost"]
        assert sorted(pubsub.subscriptions) == [NODE_PREFIX + "translator@localhost", NODE_PREFIX + "weather@localhost"]
        assert [c.jid for c in await reader.find("translates")] == ["translator@localhost"]
        assert [c.jid for c in await reader.find(skill="forecast")] == ["weather@localhost"]
        assert (await reader.get("weather@localhost/x")).skills == ["forecast"]
        assert await reader.get("nobody@localhost") is None

        await weather.remove()
        assert [c.jid for c in await reader.list(refresh=True)] == ["translator@localhost"]
        # Nodes are subscribed only once
        assert len(pubsub.subscriptions) == 2

    @pytest.mark.asyncio
    async def test_the_list_is_cached(self):
        pubsub = FakePubSub()
        reader = AgentDirectory(agent_with(pubsub, "assistant@localhost"), cache_seconds=60)
        await reader.list()
        await AgentDirectory(agent_with(pubsub, "late@localhost")).publish(AgentCard("late@localhost"))

        assert await reader.list() == []
        assert [c.jid for c in await reader.list(refresh=True)] == ["late@localhost"]

    @pytest.mark.asyncio
    async def test_cards_are_updated_when_they_are_published_again(self):
        pubsub = FakePubSub()
        reader = AgentDirectory(agent_with(pubsub, "assistant@localhost"), cache_seconds=60)
        await AgentDirectory(agent_with(pubsub, "a@localhost")).publish(AgentCard("a@localhost", description="old"))
        await reader.list()

        node = NODE_PREFIX + "a@localhost"
        event = {
            "pubsub_event": {
                "items": {
                    "node": node,
                    "item": {
                        "id": CARD_ITEM,
                        "payload": pubsub.payload(AgentCard("a@localhost", description="new").to_json()),
                    },
                }
            }
        }
        for callback in pubsub.callbacks:
            callback(event)
            callback({"something": "else"})

        assert (await reader.list())[0].description == "new"

    @pytest.mark.asyncio
    async def test_invalid_cards_are_ignored(self):
        pubsub = FakePubSub()
        pubsub.nodes[NODE_PREFIX + "bad@localhost"] = {CARD_ITEM: pubsub.payload("not json")}

        assert await AgentDirectory(agent_with(pubsub, "assistant@localhost")).list() == []

    @pytest.mark.asyncio
    async def test_a_failed_publication(self):
        pubsub = FakePubSub()
        pubsub.publish = AsyncMock(return_value=None)

        assert not await AgentDirectory(agent_with(pubsub, "a@localhost")).publish(AgentCard("a@localhost"))


class TestDiscoveryTools:
    @pytest.mark.asyncio
    async def test_find_and_ask_agents(self):
        pubsub = FakePubSub()
        await AgentDirectory(agent_with(pubsub, "translator@localhost")).publish(
            AgentCard("translator@localhost", description="Translates texts")
        )
        agent = agent_with(pubsub, "assistant@localhost")
        agent.directory = None
        await AgentDirectory(agent).publish(AgentCard("assistant@localhost"))
        behaviour = SimpleNamespace(agent=agent, ask_agent=AsyncMock(return_value="EN: hello"))
        ctx = SimpleNamespace(behaviour=behaviour, conversation_id="conv")
        find, ask = discovery_tools()

        found = await find.execute(query="translate", _tool_context=ctx)
        assert found == "- translator@localhost (translator) - Translates texts"
        assert isinstance(agent.directory, AgentDirectory)
        # The agent itself is not listed
        assert "assistant@" not in await find.execute(_tool_context=ctx)
        assert await find.execute(query="weather", _tool_context=ctx) == "No agents found."

        assert await ask.execute(agent="translator@localhost", message="hola", _tool_context=ctx) == "EN: hello"
        behaviour.ask_agent.assert_awaited_once_with(
            "translator@localhost", "hola", conversation_id="conv", timeout=ask.timeout
        )

    @pytest.mark.asyncio
    async def test_ask_only_agents_of_the_directory(self):
        pubsub = FakePubSub()
        agent = agent_with(pubsub, "assistant@localhost")
        behaviour = SimpleNamespace(agent=agent, ask_agent=AsyncMock(return_value=None))
        ctx = SimpleNamespace(behaviour=behaviour, conversation_id="conv")
        _, ask = discovery_tools(timeout=1)

        assert "not in the directory" in await ask.execute(agent="x@localhost", message="hi", _tool_context=ctx)
        assert "cannot ask itself" in await ask.execute(agent="assistant@localhost", message="hi", _tool_context=ctx)
        _, anyone = discovery_tools(timeout=1, only_directory=False)
        assert "did not answer" in await anyone.execute(agent="x@localhost", message="hi", _tool_context=ctx)
        assert "running" in await anyone.execute(agent="x@localhost", message="hi", _tool_context=None)


class TestLLMAgentCard:
    def make_agent(self, **kwargs):
        return LLMAgent(
            "translator@localhost",
            "pwd",
            provider=ScriptedProvider([]),
            description="Translates texts",
            skills=["translation"],
            tools=discovery_tools(),
            **kwargs,
        )

    def test_card(self):
        card = self.make_agent().card()

        assert card.jid == "translator@localhost"
        assert card.description == "Translates texts"
        assert card.skills == ["translation"]
        assert [t["name"] for t in card.tools] == ["find_agents", "ask_agent"]

    @pytest.mark.asyncio
    async def test_the_card_is_published_and_removed(self):
        pubsub = FakePubSub()
        agent = self.make_agent(directory=True)
        agent.pubsub = pubsub
        with patch.object(agent, "add_behaviour"):
            await agent.setup()
        assert NODE_PREFIX + "translator@localhost" in pubsub.nodes

        with patch.object(agent, "is_alive", return_value=True), patch("spade.agent.Agent.stop", AsyncMock()):
            await agent.stop()
        assert pubsub.nodes == {}

    @pytest.mark.asyncio
    async def test_a_server_without_pubsub_does_not_stop_the_agent(self):
        agent = self.make_agent(directory=True)
        agent.pubsub = FakePubSub()
        agent.pubsub.create = AsyncMock(side_effect=RuntimeError("no pubsub"))

        assert not await agent.publish_card()

    @pytest.mark.asyncio
    async def test_a_given_directory_is_used(self):
        pubsub = FakePubSub()
        agent = self.make_agent(directory=True)
        agent.pubsub = pubsub
        agent.directory = AgentDirectory(agent, service="pubsub.example.org")

        assert await agent.publish_card()
        assert pubsub.services == {"pubsub.example.org"}
        assert [c.jid for c in await agent.find_agents()] == ["translator@localhost"]

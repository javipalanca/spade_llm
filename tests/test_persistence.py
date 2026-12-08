"""Conversation stores and resuming conversations after a restart."""

from typing import List
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm import AgentHooks, ScriptedProvider
from spade_llm.behaviour import LLMBehaviour
from spade_llm.persistence import (
    InMemoryConversationStore,
    RedisConversationStore,
    SQLiteConversationStore,
)


def make_message(body: str, thread: str = "conv") -> Message:
    msg = Message(to="llm@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


async def process(behaviour: LLMBehaviour, *bodies: str, thread: str = "conv") -> List[str]:
    behaviour.send.reset_mock()
    for body in bodies:
        behaviour.receive = AsyncMock(return_value=make_message(body, thread))
        await behaviour.run()
    await behaviour.wait_pending()
    return [call.args[0].body for call in behaviour.send.call_args_list]


def echo_provider() -> ScriptedProvider:
    """Answers with the number of user messages it sees and the last one."""

    def answer(messages, tools):
        users = [m["content"] for m in messages if m["role"] == "user"]
        return f"{len(users)}: {users[-1]}"

    return ScriptedProvider(default=answer)


def make_behaviour(store=None, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=echo_provider(), conversation_store=store, **kwargs)
    behaviour.send = AsyncMock()
    return behaviour


@pytest.fixture(params=["memory", "sqlite", "redis"])
async def store(request, tmp_path):
    if request.param == "memory":
        store = InMemoryConversationStore(namespace="agent@localhost")
    elif request.param == "sqlite":
        store = SQLiteConversationStore(str(tmp_path / "db" / "conversations.db"), namespace="agent@localhost")
    else:
        fakeredis = pytest.importorskip("fakeredis")
        store = RedisConversationStore(client=fakeredis.FakeAsyncRedis(decode_responses=True), namespace="agent")
    yield store
    await store.close()


class TestStores:
    @pytest.mark.asyncio
    async def test_save_load_delete(self, store):
        assert await store.load("c1") is None
        await store.save("c1", {"messages": [{"role": "user", "content": "hola ñ"}], "n": 1})
        await store.save("c2", {"n": 2})
        await store.save("c1", {"messages": [], "n": 3})  # replaces

        assert await store.load("c1") == {"messages": [], "n": 3}
        assert sorted(await store.list_conversations()) == ["c1", "c2"]

        await store.delete("c1")
        assert await store.load("c1") is None
        assert await store.list_conversations() == ["c2"]

    @pytest.mark.asyncio
    async def test_values_json_does_not_know_are_saved_as_text(self, store):
        class Thing:
            def __str__(self):
                return "thing"

        await store.save("c", {"value": Thing()})
        assert await store.load("c") == {"value": "thing"}

    @pytest.mark.asyncio
    async def test_interrupts(self, store):
        await store.save_interrupt({"interrupt_id": "i1", "conversation_id": "c1"})
        await store.save_interrupt({"interrupt_id": "i2", "conversation_id": "c2"})
        await store.delete_interrupt("i1")
        assert await store.load_interrupts() == [{"interrupt_id": "i2", "conversation_id": "c2"}]

    @pytest.mark.asyncio
    async def test_namespaces_are_separate(self, store):
        await store.save("c", {"owner": "first"})
        await store.save_interrupt({"interrupt_id": "i", "owner": "first"})
        store.namespace = "other@localhost"
        assert await store.load("c") is None
        assert await store.list_conversations() == []
        assert await store.load_interrupts() == []

    @pytest.mark.asyncio
    async def test_can_be_used_after_close(self, store):
        await store.save("c", {"n": 1})
        await store.close()
        assert await store.load("c") == {"n": 1}


class TestResumeAfterRestart:
    @pytest.mark.asyncio
    async def test_conversation_continues_in_a_new_behaviour(self, store):
        class CountMessages(AgentHooks):
            def before_agent(self, ctx):
                ctx.state["seen"] = ctx.state.get("seen", 0) + 1

        first = make_behaviour(store, hooks=[CountMessages()], max_interactions_per_conversation=5)
        assert await process(first, "hello", "how are you?") == ["1: hello", "2: how are you?"]

        # The agent restarts: a new behaviour with the same store
        second = make_behaviour(store, hooks=[CountMessages()], max_interactions_per_conversation=5)
        assert await process(second, "remember me?") == ["3: remember me?"]

        history = second.context.get_conversation_history("conv")
        assert [m["content"] for m in history] == [
            "hello",
            "1: hello",
            "how are you?",
            "2: how are you?",
            "remember me?",
            "3: remember me?",
        ]
        assert second.get_conversation_data("conv") == {"seen": 3}
        assert second.get_conversation_state("conv")["interaction_count"] == 3
        assert second.get_usage("conv").llm_calls == 3

    @pytest.mark.asyncio
    async def test_limits_survive_the_restart(self, store):
        first = make_behaviour(store, max_interactions_per_conversation=1)
        await process(first, "one")

        second = make_behaviour(store, max_interactions_per_conversation=1)
        assert await process(second, "two") == ["This conversation has reached the maximum limit of 1 interactions."]

    @pytest.mark.asyncio
    async def test_other_conversations_are_independent(self, store):
        first = make_behaviour(store)
        await process(first, "in a", thread="a")
        second = make_behaviour(store)
        assert await process(second, "in b", thread="b") == ["1: in b"]


class TestMemoryLimit:
    @pytest.mark.asyncio
    async def test_without_store_old_conversations_are_forgotten(self):
        behaviour = make_behaviour(max_conversations=2)
        for thread in ("a", "b", "c"):
            await process(behaviour, f"first in {thread}", thread=thread)

        assert not behaviour.context.has_conversation("a")
        assert behaviour.context.has_conversation("b") and behaviour.context.has_conversation("c")
        # "a" starts again from scratch
        assert await process(behaviour, "again", thread="a") == ["1: again"]
        # ...and "b" is now the least recently used one
        assert not behaviour.context.has_conversation("b")

    @pytest.mark.asyncio
    async def test_with_store_old_conversations_are_reloaded(self):
        store = InMemoryConversationStore()
        behaviour = make_behaviour(store, max_conversations=1)
        await process(behaviour, "first in a", thread="a")
        await process(behaviour, "first in b", thread="b")

        assert not behaviour.context.has_conversation("a")
        assert await process(behaviour, "second in a", thread="a") == ["2: second in a"]
        assert behaviour.get_usage().llm_calls == 3

    @pytest.mark.asyncio
    async def test_conversations_in_progress_are_not_evicted(self):
        behaviour = make_behaviour(max_conversations=1)
        behaviour.conversations.touch("busy")
        async with behaviour.conversations.scope("busy"):  # a message of "busy" is being processed
            await process(behaviour, "hi", thread="other")
            assert "busy" in behaviour.conversations.recent()

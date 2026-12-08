"""Where the memories are stored: memory_path, ":memory:" and SPADE_LLM_MEMORY_PATH."""

from pathlib import Path

import pytest

from spade_llm import LLMAgent, ScriptedProvider
from spade_llm.memory import AgentBaseMemory, AgentInteractionMemory

DEFAULT_DIR = Path("spade_llm/data/agent_memory")


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """Run every test in an empty directory, without SPADE_LLM_MEMORY_PATH."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SPADE_LLM_MEMORY_PATH", raising=False)
    return tmp_path


def files(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


class TestBaseMemoryInRam:
    @pytest.mark.asyncio
    async def test_memory_path_memory_keeps_the_database_in_ram(self, isolated_cwd):
        memory = AgentBaseMemory("agent@localhost", memory_path=":memory:")
        assert memory.backend.is_in_memory

        await memory.store_memory("fact", "The API needs a token")
        results = await memory.search_memories("token")
        assert [m.content for m in results] == ["The API needs a token"]
        await memory.cleanup()

        assert list(isolated_cwd.iterdir()) == []  # no ":memory:" directory, no file

    @pytest.mark.asyncio
    async def test_llm_agent_with_memory_in_ram(self, isolated_cwd):
        agent = LLMAgent(
            "agent@localhost",
            "secret",
            provider=ScriptedProvider([]),
            agent_base_memory=(True, ":memory:"),
        )
        assert agent.agent_base_memory.backend.is_in_memory
        await agent.agent_base_memory.store_memory("fact", "x")
        await agent.agent_base_memory.cleanup()
        assert list(isolated_cwd.iterdir()) == []

    @pytest.mark.asyncio
    async def test_every_operation_works_in_ram(self):
        memory = AgentBaseMemory("agent@localhost", memory_path=":memory:")
        first = await memory.store_memory("fact", "The API needs a token")
        await memory.store_memory("preference", "Answers in JSON")

        assert len(await memory.search_memories("token")) == 1  # also updates the access
        assert [m.content for m in await memory.get_memories_by_category("preference")] == ["Answers in JSON"]
        assert len(await memory.get_recent_memories()) == 2
        stats = await memory.get_memory_stats()
        assert stats["total_memories"] == 2
        assert stats["category_counts"] == {"fact": 1, "preference": 1}
        assert await memory.delete_memory(first) is True
        assert (await memory.get_memory_stats())["total_memories"] == 1
        await memory.cleanup()

    @pytest.mark.asyncio
    async def test_each_in_memory_database_is_separate(self):
        first = AgentBaseMemory("a@localhost", memory_path=":memory:")
        second = AgentBaseMemory("b@localhost", memory_path=":memory:")
        await first.store_memory("fact", "only in the first one")
        assert await second.search_memories("first") == []
        await first.cleanup()
        await second.cleanup()


class TestMemoryPathEnvironmentVariable:
    @pytest.mark.asyncio
    async def test_base_memory_uses_the_environment_variable(self, isolated_cwd, monkeypatch):
        monkeypatch.setenv("SPADE_LLM_MEMORY_PATH", str(isolated_cwd / "env_memory"))
        memory = AgentBaseMemory("agent@localhost")
        await memory.store_memory("fact", "x")
        await memory.cleanup()
        assert files(isolated_cwd) == ["env_memory/agent_localhost_base_memory.db"]

    def test_interaction_memory_uses_the_environment_variable(self, isolated_cwd, monkeypatch):
        monkeypatch.setenv("SPADE_LLM_MEMORY_PATH", str(isolated_cwd / "env_memory"))
        memory = AgentInteractionMemory("agent@localhost")
        memory.add_information("conv", "The other agent answers in JSON")
        assert files(isolated_cwd) == ["env_memory/agent_localhost_interactions.json"]

    def test_llm_agent_uses_the_environment_variable(self, isolated_cwd, monkeypatch):
        monkeypatch.setenv("SPADE_LLM_MEMORY_PATH", str(isolated_cwd / "env_memory"))
        agent = LLMAgent(
            "agent@localhost",
            "secret",
            provider=ScriptedProvider([]),
            interaction_memory=True,
            agent_base_memory=True,
        )
        assert agent.interaction_memory.storage_path.parent == isolated_cwd / "env_memory"
        assert Path(agent.agent_base_memory.backend.db_path).parent == isolated_cwd / "env_memory"

    def test_an_explicit_path_wins_over_the_environment_variable(self, isolated_cwd, monkeypatch):
        monkeypatch.setenv("SPADE_LLM_MEMORY_PATH", str(isolated_cwd / "env_memory"))
        memory = AgentInteractionMemory("agent@localhost", memory_path=str(isolated_cwd / "explicit"))
        base = AgentBaseMemory("agent@localhost", memory_path=str(isolated_cwd / "explicit"))
        assert memory.storage_path.parent == isolated_cwd / "explicit"
        assert Path(base.backend.db_path).parent == isolated_cwd / "explicit"

    def test_without_the_variable_the_default_path_is_used(self, isolated_cwd):
        memory = AgentInteractionMemory("agent@localhost")
        base = AgentBaseMemory("agent@localhost")
        assert memory.storage_path.parent == DEFAULT_DIR
        assert Path(base.backend.db_path).parent == DEFAULT_DIR

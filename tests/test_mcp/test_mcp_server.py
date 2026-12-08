"""SPADE agents as the tools of an MCP server (works with mcp 1.x and 2.x)."""

from typing import Any, Dict, List, Optional, Tuple

import pytest

from spade_llm.multiagent import AgentCard
from spade_llm.protocols import create_mcp_server, run_mcp_server


class FakeGateway:
    """Answers like an agent that repeats what it is told."""

    def __init__(self, answers: Optional[Dict[str, Optional[str]]] = None, cards: Optional[List[AgentCard]] = None):
        self.timeout = 120.0
        self.answers = answers or {}
        self.cards = cards or []
        self.calls: List[Tuple[str, str, Optional[str], Any]] = []

    async def ask(self, to, body, conversation_id=None, timeout=None):
        self.calls.append((to, body, conversation_id, timeout))
        return self.answers.get(to, f"{to} got: {body}")

    async def find_agents(self, query=None, skill=None):
        return [card for card in self.cards if card.matches(query, skill)]

    async def get_card(self, jid):
        return next((card for card in self.cards if card.jid == jid), None)


async def call(server, name: str, arguments: Dict[str, Any]) -> Tuple[str, bool]:
    """The text of the result of a tool and whether it is an error (mcp 1.x and 2.x)."""
    try:
        result = await server.call_tool(name, arguments)
    except Exception as e:  # mcp 1.x raises ToolError
        return str(e), True
    if isinstance(result, tuple):  # mcp 1.x: (content, structured)
        result = result[0]
    if hasattr(result, "content"):  # mcp 2.x: CallToolResult
        text = "".join(getattr(block, "text", "") for block in result.content)
        return text, bool(getattr(result, "is_error", False))
    return "".join(getattr(block, "text", "") for block in result), False


class TestCreateMcpServer:
    @pytest.mark.asyncio
    async def test_each_agent_is_a_tool(self):
        server = create_mcp_server(
            FakeGateway(),
            [
                AgentCard(jid="translator@localhost", description="Translates", skills=["translation"]),
                "writer@localhost",
            ],
        )

        tools = {tool.name: tool for tool in await server.list_tools()}

        assert set(tools) == {"ask_translator", "ask_writer"}
        assert tools["ask_translator"].description.startswith("Translates (Ask the agent translator@localhost")
        assert "Skills: translation." in tools["ask_translator"].description
        schema = tools["ask_writer"].inputSchema if hasattr(tools["ask_writer"], "inputSchema") else None
        schema = schema or tools["ask_writer"].input_schema
        assert schema["required"] == ["message"]
        assert set(schema["properties"]) == {"message", "conversation_id"}

    @pytest.mark.asyncio
    async def test_a_dict_gives_the_descriptions(self):
        server = create_mcp_server(FakeGateway(), {"a@localhost": "Agent A"})

        (tool,) = await server.list_tools()

        assert tool.name == "ask_a" and tool.description.startswith("Agent A")

    @pytest.mark.asyncio
    async def test_a_tool_asks_its_agent_in_the_conversation(self):
        gateway = FakeGateway()
        server = create_mcp_server(gateway, ["writer@localhost"], timeout=7)

        text, error = await call(server, "ask_writer", {"message": "hello", "conversation_id": "c1"})
        await call(server, "ask_writer", {"message": "again"})

        assert (text, error) == ("writer@localhost got: hello", False)
        assert gateway.calls == [("writer@localhost", "hello", "c1", 7), ("writer@localhost", "again", None, 7)]

    @pytest.mark.asyncio
    async def test_the_timeout_of_the_gateway_is_the_default(self):
        gateway = FakeGateway()
        server = create_mcp_server(gateway, ["writer@localhost"])

        await call(server, "ask_writer", {"message": "hello"})

        assert gateway.calls[0][3] == 120.0

    @pytest.mark.asyncio
    async def test_no_answer_is_an_error(self):
        server = create_mcp_server(FakeGateway({"writer@localhost": None}), ["writer@localhost"], timeout=3)

        text, error = await call(server, "ask_writer", {"message": "hello"})

        assert error and "did not answer within 3 seconds" in text

    def test_two_agents_with_the_same_tool_name_are_refused(self):
        with pytest.raises(ValueError, match="ask_writer"):
            create_mcp_server(FakeGateway(), ["writer@localhost", "writer@other.org"])

    @pytest.mark.asyncio
    async def test_without_directory_there_are_no_directory_tools(self):
        server = create_mcp_server(FakeGateway(), ["writer@localhost"])

        assert [tool.name for tool in await server.list_tools()] == ["ask_writer"]


class TestDirectoryTools:
    @pytest.fixture
    def gateway(self):
        return FakeGateway(
            cards=[
                AgentCard(jid="translator@localhost", description="Translates", skills=["translation"]),
                AgentCard(jid="writer@localhost", description="Writes"),
            ]
        )

    @pytest.mark.asyncio
    async def test_find_agents(self, gateway):
        server = create_mcp_server(gateway, directory=True)

        assert {tool.name for tool in await server.list_tools()} == {"find_agents", "ask_agent"}
        text, _ = await call(server, "find_agents", {"skill": "translation"})
        assert text == "translator@localhost (translator) - Translates - skills: translation"
        text, _ = await call(server, "find_agents", {"query": "nobody"})
        assert text == "No agents found."

    @pytest.mark.asyncio
    async def test_ask_an_agent_of_the_directory(self, gateway):
        server = create_mcp_server(gateway, directory=True)

        text, error = await call(
            server, "ask_agent", {"jid": "writer@localhost", "message": "hi", "conversation_id": "c"}
        )

        assert (text, error) == ("writer@localhost got: hi", False)
        assert gateway.calls == [("writer@localhost", "hi", "c", 120.0)]

    @pytest.mark.asyncio
    async def test_agents_out_of_the_directory_are_not_asked(self, gateway):
        server = create_mcp_server(gateway, directory=True)

        text, error = await call(server, "ask_agent", {"jid": "stranger@localhost", "message": "hi"})

        assert error and "not in the directory" in text
        assert gateway.calls == []

    @pytest.mark.asyncio
    async def test_the_agents_exposed_can_be_asked_too(self, gateway):
        server = create_mcp_server(gateway, ["private@localhost"], directory=True)

        _, error = await call(server, "ask_agent", {"jid": "private@localhost", "message": "hi"})

        assert not error


class FakeServer:
    def __init__(self, http_kwargs: bool):
        self.runs: List[Any] = []
        self.settings = type("Settings", (), {})()
        if http_kwargs:

            async def run_streamable_http_async(host="127.0.0.1", port=8000):
                self.runs.append(("http", host, port))

        else:

            async def run_streamable_http_async():
                self.runs.append(("http", self.settings.host, self.settings.port))

        self.run_streamable_http_async = run_streamable_http_async

    async def run_stdio_async(self):
        self.runs.append(("stdio",))


class TestRunMcpServer:
    @pytest.mark.asyncio
    async def test_stdio(self):
        server = FakeServer(http_kwargs=True)
        await run_mcp_server(server)
        assert server.runs == [("stdio",)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("http_kwargs", [True, False], ids=["mcp 2.x", "mcp 1.x"])
    async def test_http(self, http_kwargs):
        server = FakeServer(http_kwargs)
        await run_mcp_server(server, "http", host="0.0.0.0", port=9000)
        assert server.runs == [("http", "0.0.0.0", 9000)]

    @pytest.mark.asyncio
    async def test_unknown_transport(self):
        with pytest.raises(ValueError, match="Unknown MCP transport"):
            await run_mcp_server(FakeServer(True), "carrier-pigeon")

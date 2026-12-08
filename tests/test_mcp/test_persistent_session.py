"""MCP sessions against a real server (tests/test_mcp/servers/counter_server.py).

They run with the installed mcp version (1.x or 2.x)."""

import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from spade_llm.mcp import StdioServerConfig, StreamableHttpServerConfig, get_mcp_server_tools

SERVER = str(Path(__file__).parent / "servers" / "counter_server.py")


def text(result) -> str:
    return result["text"]


async def stdio_tools(**config):
    cfg = StdioServerConfig(name="c", command=sys.executable, args=[SERVER], read_timeout_seconds=20, **config)
    return {tool.name.removeprefix("c_"): tool for tool in await get_mcp_server_tools(cfg)}


class TestPersistentStdioSession:
    @pytest.mark.asyncio
    async def test_calls_share_one_server_process(self):
        tools = await stdio_tools()
        try:
            # All the tools of a server share one session
            assert len({id(tool.session) for tool in tools.values()}) == 1

            assert [text(await tools["increment"].execute()) for _ in range(3)] == ["1", "2", "3"]
            assert text(await tools["pid"].execute()) == text(await tools["pid"].execute())
        finally:
            await tools["pid"].session.close()

    @pytest.mark.asyncio
    async def test_concurrent_calls_on_one_connection(self):
        tools = await stdio_tools()
        try:
            results = await asyncio.gather(*(tools["increment"].execute() for _ in range(5)))
            assert sorted(int(text(r)) for r in results) == [1, 2, 3, 4, 5]
        finally:
            await tools["pid"].session.close()

    @pytest.mark.asyncio
    async def test_close(self):
        tools = await stdio_tools()
        session = tools["pid"].session
        assert session.is_connected

        await session.close()
        assert not session.is_connected
        await session.close()  # closing twice is fine

    @pytest.mark.asyncio
    async def test_reconnects_after_the_server_dies(self):
        tools = await stdio_tools()
        try:
            first_pid = text(await tools["pid"].execute())
            await tools["increment"].execute()

            with pytest.raises(RuntimeError):
                await tools["crash"].execute()
            assert not tools["pid"].session.is_connected

            # The next call starts a new server
            assert text(await tools["pid"].execute()) != first_pid
            assert text(await tools["increment"].execute()) == "1"
        finally:
            await tools["pid"].session.close()


class TestNonPersistentStdioSession:
    @pytest.mark.asyncio
    async def test_every_call_starts_the_server(self):
        tools = await stdio_tools(persistent=False)

        assert [text(await tools["increment"].execute()) for _ in range(2)] == ["1", "1"]
        assert text(await tools["pid"].execute()) != text(await tools["pid"].execute())
        assert not tools["pid"].session.is_connected


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_server():
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, SERVER, "http", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    pytest.fail("MCP HTTP test server did not start")
                time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


class TestStreamableHttpSession:
    @pytest.mark.asyncio
    async def test_persistent_connection(self, http_server):
        cfg = StreamableHttpServerConfig(name="h", url=http_server)
        tools = {tool.name.removeprefix("h_"): tool for tool in await get_mcp_server_tools(cfg)}
        try:
            assert sorted(tools) == ["crash", "increment", "pid"]
            assert [text(await tools["increment"].execute()) for _ in range(2)] == ["1", "2"]
        finally:
            await tools["pid"].session.close()

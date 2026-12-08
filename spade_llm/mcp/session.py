"""Session management for MCP server connections."""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import timedelta
from importlib.metadata import version
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

import mcp
import mcp.types
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client

from .config import (
    MCPServerConfig,
    SseServerConfig,
    StdioServerConfig,
    StreamableHttpServerConfig,
)

#: mcp 2.x takes timeouts in seconds (float) and renamed the Streamable HTTP client
MCP_V2 = int(version("mcp").split(".")[0]) >= 2

# Streamable HTTP transport: streamable_http_client (mcp 2.x and recent 1.x) or the
# deprecated streamablehttp_client (older 1.x)
HAS_STREAMABLE_HTTP = True
try:
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    _NEW_STREAMABLE_HTTP = True
except ImportError:
    _NEW_STREAMABLE_HTTP = False
    try:
        from mcp.client.streamable_http import streamablehttp_client
    except ImportError:
        HAS_STREAMABLE_HTTP = False

logger = logging.getLogger(__name__)


def _is_connection_lost(error: BaseException) -> bool:
    """Whether an error from a session means its connection to the server is closed."""
    import anyio

    if isinstance(error, (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream)):
        return True
    error_data = getattr(error, "error", None)
    return getattr(error_data, "code", None) == mcp.types.CONNECTION_CLOSED


def _timeout(seconds: float) -> Union[float, timedelta]:
    """A timeout for the installed mcp version (seconds in 2.x, timedelta in 1.x)."""
    return seconds if MCP_V2 else timedelta(seconds=seconds)


@asynccontextmanager
async def _streamable_http_streams(config: "StreamableHttpServerConfig") -> AsyncGenerator[tuple, None]:
    """Open the Streamable HTTP transport and yield its (read, write) streams."""
    if _NEW_STREAMABLE_HTTP:
        if MCP_V2:
            from httpx2 import Timeout
        else:
            from httpx import Timeout

        http_client = create_mcp_http_client(
            headers=config.headers,
            timeout=Timeout(config.timeout, read=config.sse_read_timeout),
        )
        async with http_client:
            async with streamable_http_client(
                config.url, http_client=http_client, terminate_on_close=config.terminate_on_close
            ) as streams:
                yield streams[0], streams[1]
    else:
        async with streamablehttp_client(
            url=config.url,
            headers=config.headers,
            timeout=timedelta(seconds=config.timeout),
            sse_read_timeout=timedelta(seconds=config.sse_read_timeout),
            terminate_on_close=config.terminate_on_close,
        ) as streams:
            yield streams[0], streams[1]


def create_stdio_params(config: StdioServerConfig) -> StdioServerParameters:
    """Convert a StdioServerConfig to StdioServerParameters.

    Args:
        config: The configuration to convert.

    Returns:
        StdioServerParameters compatible with the MCP library.
    """
    return StdioServerParameters(
        command=config.command,
        args=config.args,
        env=config.env,
        cwd=config.cwd,
        encoding=config.encoding,
        encoding_error_handler=config.encoding_error_handler,
    )


@asynccontextmanager
async def create_mcp_session(
    config: MCPServerConfig,
) -> AsyncGenerator[ClientSession, None]:
    """Create an MCP client session for a server.

    Args:
        config: The server configuration.

    Yields:
        A connected MCP client session.

    Raises:
        ValueError: If the configuration type is not supported.
        RuntimeError: If there is an error connecting to the server.
    """
    try:
        if isinstance(config, StdioServerConfig):
            stdio_params = create_stdio_params(config)
            async with stdio_client(stdio_params) as (read, write):
                async with ClientSession(
                    read_stream=read,
                    write_stream=write,
                    read_timeout_seconds=_timeout(config.read_timeout_seconds),
                ) as session:
                    yield session
        elif isinstance(config, SseServerConfig):
            async with sse_client(
                url=config.url,
                headers=config.headers,
                timeout=config.timeout,
                sse_read_timeout=config.sse_read_timeout,
            ) as (read, write):
                async with ClientSession(read_stream=read, write_stream=write) as session:
                    yield session
        elif isinstance(config, StreamableHttpServerConfig):
            if not HAS_STREAMABLE_HTTP:
                raise RuntimeError(
                    "Streamable HTTP transport is not available in the installed MCP version. "
                    "Please upgrade MCP to use this transport: pip install --upgrade mcp"
                )
            async with _streamable_http_streams(config) as (read, write):
                async with ClientSession(
                    read_stream=read,
                    write_stream=write,
                    read_timeout_seconds=_timeout(config.sse_read_timeout),
                ) as session:
                    yield session
        else:
            raise ValueError(f"Unsupported server configuration type: {type(config)}")
    except Exception as e:
        logger.error(f"Error connecting to MCP server {config.name}: {e}")
        raise RuntimeError(f"Failed to connect to MCP server: {e}") from e


class MCPSession:
    """Manages communication with MCP servers.

    This class provides a higher-level interface for working with MCP servers,
    including connection management and tools caching.

    With ``config.persistent`` (the default) one connection is opened on first use
    and reused by every call until :meth:`close`; if it drops, the next call opens a
    new one. Without it, every call opens and closes its own connection.
    """

    def __init__(self, config: MCPServerConfig):
        """Initialize the MCP session.

        Args:
            config: The server configuration.
        """
        self.config = config
        self._tools_cache: Optional[List[mcp.types.Tool]] = None
        self._lock = asyncio.Lock()
        # Persistent connection: owned by a task, because the MCP clients must be
        # entered and exited from the same task
        self._connect_lock = asyncio.Lock()
        self._session: Optional[ClientSession] = None
        self._runner: Optional[asyncio.Task] = None
        self._closing: Optional[asyncio.Event] = None

    @property
    def is_connected(self) -> bool:
        """Whether a persistent connection is open."""
        return self._session is not None and self._runner is not None and not self._runner.done()

    async def _connection(self) -> ClientSession:
        """Return the persistent connection, opening it if needed."""
        if self.is_connected:
            return self._session
        async with self._connect_lock:
            if self.is_connected:
                return self._session
            ready: asyncio.Future = asyncio.get_running_loop().create_future()
            self._closing = asyncio.Event()
            self._runner = asyncio.create_task(
                self._run_connection(ready, self._closing), name=f"mcp-{self.config.name}"
            )
            self._session = await ready
            logger.info(f"Connected to MCP server {self.config.name}")
            return self._session

    async def _run_connection(self, ready: asyncio.Future, closing: asyncio.Event) -> None:
        """Open the connection, publish it and keep it open until close()."""
        try:
            async with create_mcp_session(self.config) as session:
                await session.initialize()
                ready.set_result(session)
                await closing.wait()
        except asyncio.CancelledError:
            if not ready.done():
                ready.cancel()
            raise
        except Exception as e:
            if not ready.done():
                ready.set_exception(e)
            else:
                logger.warning(f"Connection to MCP server {self.config.name} lost: {e}")
        finally:
            self._session = None

    async def close(self) -> None:
        """Close the persistent connection, if open."""
        runner, closing = self._runner, self._closing
        self._runner = None
        if runner is None or runner.done():
            return
        closing.set()
        try:
            await asyncio.wait_for(asyncio.shield(runner), timeout=5)
        except (asyncio.TimeoutError, Exception):
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
        self._session = None
        logger.info(f"Closed connection to MCP server {self.config.name}")

    async def get_tools(self) -> List[mcp.types.Tool]:
        """Get the list of tools from the server.

        Returns:
            A list of available tools on the server.

        Raises:
            RuntimeError: If there is an error fetching the tools.
        """
        # Use cached tools if available and caching is enabled
        if self.config.cache_tools and self._tools_cache is not None:
            return self._tools_cache

        async with self._lock:
            # Check cache again in case another task filled it while waiting
            if self.config.cache_tools and self._tools_cache is not None:
                return self._tools_cache

            try:
                if self.config.persistent:
                    session = await self._connection()
                    try:
                        tools_response = await session.list_tools()
                    except Exception as e:
                        if _is_connection_lost(e):
                            await self.close()
                        raise
                else:
                    async with create_mcp_session(self.config) as session:
                        # Initialize the session
                        await session.initialize()

                        # Fetch the tools
                        tools_response = await session.list_tools()

                # Cache the tools if requested
                if self.config.cache_tools:
                    self._tools_cache = tools_response.tools

                return tools_response.tools
            except Exception as e:
                logger.error(f"Error fetching tools from MCP server {self.config.name}: {e}")
                raise RuntimeError(f"Failed to fetch tools from MCP server: {e}") from e

    def invalidate_cache(self) -> None:
        """Invalidate the tools cache."""
        self._tools_cache = None

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> mcp.types.CallToolResult:
        """Call a tool on the server.

        Args:
            tool_name: The name of the tool to call.
            arguments: The arguments to pass to the tool.

        Returns:
            The result of the tool call.

        Raises:
            RuntimeError: If there is an error calling the tool.
        """
        try:
            if self.config.persistent:
                session = await self._connection()
                try:
                    return await session.call_tool(tool_name, arguments)
                except Exception as e:
                    if _is_connection_lost(e):
                        # The server closed the connection: the next call opens a new one
                        logger.warning(f"Connection to MCP server {self.config.name} lost: {e}")
                        await self.close()
                    raise
            async with create_mcp_session(self.config) as session:
                # Initialize the session
                await session.initialize()

                # Call the tool
                return await session.call_tool(tool_name, arguments)
        except Exception as e:
            logger.error(f"Error calling tool {tool_name} on MCP server {self.config.name}: {e}")
            raise RuntimeError(f"Failed to call tool {tool_name}: {e}") from e

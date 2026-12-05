"""Small stdio MCP server for the integration tests (works with mcp 1.x and 2.x).

Its state (a counter) and its process id show whether calls share one connection.
"""

import os
import sys

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

server = Server("counter")
count = 0


@server.tool()
def increment() -> str:
    """Add one to the counter and return it."""
    global count
    count += 1
    return str(count)


@server.tool()
def pid() -> str:
    """Return the process id of the server."""
    return str(os.getpid())


@server.tool()
def crash() -> str:
    """Exit the server process abruptly."""
    os._exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "http":
        # Streamable HTTP on 127.0.0.1:<port>/mcp
        port = int(sys.argv[2])
        try:  # mcp 2.x
            server.run(transport="streamable-http", host="127.0.0.1", port=port)
        except TypeError:  # mcp 1.x
            server.settings.host = "127.0.0.1"
            server.settings.port = port
            server.run(transport="streamable-http")
    else:
        server.run()

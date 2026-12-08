"""SPADE agents as the tools of an MCP server (for Claude Desktop, IDEs and other MCP clients)."""

import inspect
import logging
from typing import Annotated, Any, Dict, Iterable, List, Mapping, Optional, Union

from pydantic import Field

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer
    from mcp.server.fastmcp.exceptions import ToolError

from ..multiagent.directory import AgentCard
from ..multiagent.handoff import _identifier
from ..multiagent.requests import bare_jid
from .gateway import GatewayAgent

logger = logging.getLogger("spade_llm.protocols")

#: The agents of an MCP server: JIDs, cards, or JID → description
AgentsSpec = Union[Iterable[Union[str, AgentCard]], Mapping[str, str]]

_CONVERSATION_HELP = (
    "Optional. Use the same id in several calls to continue a conversation "
    "(the agent remembers what it was told); leave it empty for a new one."
)


def _cards(agents: Optional[AgentsSpec]) -> List[AgentCard]:
    if not agents:
        return []
    if isinstance(agents, Mapping):
        return [AgentCard(jid=jid, description=description or "") for jid, description in agents.items()]
    return [agent if isinstance(agent, AgentCard) else AgentCard(jid=str(agent)) for agent in agents]


def _tool_description(card: AgentCard) -> str:
    text = f"Ask the agent {card.jid} and get its answer."
    if card.description:
        text = f"{card.description} ({text})"
    if card.skills:
        text += " Skills: " + ", ".join(card.skills) + "."
    return text


def _unanswered(jid: str, timeout: Optional[float]) -> ToolError:
    # A ToolError: the MCP client gets the message (other errors are hidden)
    return ToolError(f"{jid} did not answer within {timeout} seconds")


def _ask_function(gateway: GatewayAgent, jid: str, timeout: Optional[float]):
    async def ask(
        message: Annotated[str, Field(description="The request for the agent, with all the information it needs")],
        conversation_id: Annotated[str, Field(description=_CONVERSATION_HELP)] = "",
    ) -> str:
        answer = await gateway.ask(jid, message, conversation_id=conversation_id or None, timeout=timeout)
        if answer is None:
            raise _unanswered(jid, timeout)
        return answer

    return ask


def create_mcp_server(
    gateway: GatewayAgent,
    agents: Optional[AgentsSpec] = None,
    directory: bool = False,
    name: str = "spade-llm",
    timeout: Optional[float] = None,
    instructions: Optional[str] = None,
) -> Any:
    """
    An MCP server whose tools ask SPADE agents through a gateway.

    Each agent is a tool ``ask_<name of the agent>(message, conversation_id)``. With
    ``directory=True`` the server also has the tools ``find_agents(query, skill)``
    and ``ask_agent(jid, message, conversation_id)``, to search the directory of
    agents and ask any agent of it.

    Args:
        gateway: The gateway that sends the requests (it must be running to answer).
        agents: The agents exposed: JIDs, ``AgentCard`` objects, or a dict
            JID → description.
        directory: Add the tools to search and ask the agents of the directory.
        name: The name of the MCP server.
        timeout: Seconds to wait for an answer (default: the one of the gateway).
        instructions: Instructions of the server for the MCP client.

    Returns:
        The MCP server (``MCPServer`` with mcp 2.x, ``FastMCP`` with mcp 1.x). Run it
        with :func:`run_mcp_server`, or with its own ``run_*_async`` methods.
    """
    server = _MCPServer(name, instructions=instructions)
    wait = gateway.timeout if timeout is None else timeout
    names: Dict[str, str] = {}

    for card in _cards(agents):
        tool_name = f"ask_{_identifier(card.jid.split('@', 1)[0])}"
        if tool_name in names:
            raise ValueError(f"{card.jid} and {names[tool_name]} would be the same tool {tool_name}")
        names[tool_name] = card.jid
        server.add_tool(
            _ask_function(gateway, card.jid, wait),
            name=tool_name,
            description=_tool_description(card),
            structured_output=False,
        )

    if directory:

        async def find_agents(
            query: Annotated[str, Field(description="Words that must all appear in the card (optional)")] = "",
            skill: Annotated[str, Field(description="A skill the agents must have (optional)")] = "",
        ) -> str:
            cards = await gateway.find_agents(query or None, skill or None)
            if not cards:
                return "No agents found."
            return "\n".join(card.summary() for card in cards)

        async def ask_agent(
            jid: Annotated[str, Field(description="The JID of the agent (from find_agents)")],
            message: Annotated[str, Field(description="The request for the agent, with all the information it needs")],
            conversation_id: Annotated[str, Field(description=_CONVERSATION_HELP)] = "",
        ) -> str:
            # Only the agents of the directory (or the ones exposed) can be asked
            if bare_jid(jid) not in {bare_jid(j) for j in names.values()} and await gateway.get_card(jid) is None:
                raise ToolError(f"{jid} is not in the directory of agents")
            answer = await gateway.ask(jid, message, conversation_id=conversation_id or None, timeout=wait)
            if answer is None:
                raise _unanswered(jid, wait)
            return answer

        server.add_tool(
            find_agents,
            description="Search the directory of SPADE agents: JID, description and skills of each agent found.",
            structured_output=False,
        )
        server.add_tool(
            ask_agent,
            description="Ask an agent of the directory and get its answer.",
            structured_output=False,
        )

    return server


async def run_mcp_server(
    server: Any,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """
    Run an MCP server until it is stopped.

    Args:
        server: The server (see :func:`create_mcp_server`).
        transport: ``"stdio"`` (the client starts the process) or ``"http"``
            (Streamable HTTP, at ``http://<host>:<port>/mcp``).
        host: The host of the HTTP transport.
        port: The port of the HTTP transport.
    """
    if transport == "stdio":
        await server.run_stdio_async()
    elif transport in ("http", "streamable-http"):
        if "host" in inspect.signature(server.run_streamable_http_async).parameters:
            await server.run_streamable_http_async(host=host, port=port)
        else:  # mcp 1.x: host and port are settings of the server
            server.settings.host = host
            server.settings.port = port
            await server.run_streamable_http_async()
    else:
        raise ValueError(f"Unknown MCP transport: {transport} (use 'stdio' or 'http')")


async def serve_agents_mcp(
    jid: str,
    password: str,
    agents: Optional[AgentsSpec] = None,
    directory: bool = False,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    timeout: Optional[float] = None,
    name: str = "spade-llm",
    **agent_kwargs: Any,
) -> None:
    """
    Start a gateway agent and serve SPADE agents as an MCP server until it is stopped.

    This is what ``spade-llm mcp-serve`` runs.

    Args:
        jid: The JID of the gateway agent.
        password: Its password.
        agents: The agents exposed (see :func:`create_mcp_server`).
        directory: Add the tools to search and ask the agents of the directory.
        transport: ``"stdio"`` or ``"http"``.
        host: The host of the HTTP transport.
        port: The port of the HTTP transport.
        timeout: Seconds to wait for an answer (default: 120).
        name: The name of the MCP server.
        **agent_kwargs: Other arguments of the gateway agent (e.g. ``port`` of XMPP is
            ``xmpp_port`` here, to not clash with the HTTP port).
    """
    xmpp_port = agent_kwargs.pop("xmpp_port", None)
    if xmpp_port is not None:
        agent_kwargs["port"] = xmpp_port
    gateway = GatewayAgent(jid, password, **({"timeout": timeout} if timeout is not None else {}), **agent_kwargs)
    await gateway.start()
    try:
        server = create_mcp_server(gateway, agents, directory=directory, name=name)
        await run_mcp_server(server, transport, host, port)
    finally:
        await gateway.stop()

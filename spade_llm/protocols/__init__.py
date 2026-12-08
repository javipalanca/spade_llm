"""
Protocols to reach SPADE agents from outside XMPP, and outside agents from SPADE.

- MCP: SPADE agents as the tools of an MCP server (:func:`create_mcp_server`,
  ``spade-llm mcp-serve``).
- A2A: the bridge with the Agent2Agent protocol, in :mod:`spade_llm.protocols.a2a`
  (needs the ``a2a`` extra).
"""

from .gateway import GatewayAgent
from .mcp_server import create_mcp_server, run_mcp_server, serve_agents_mcp

__all__ = ["GatewayAgent", "create_mcp_server", "run_mcp_server", "serve_agents_mcp"]

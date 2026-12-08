"""SPADE_LLM command line interface."""

import argparse
import asyncio
import os
import pathlib

from .version import __version__


def has_examples(path):
    if path.is_file():
        return path.suffix == ".py" and path.name != "__init__.py"
    return any(has_examples(child) for child in path.iterdir())


def print_tree(directory, prefix=""):
    # Filter: must be .py OR a dir with .py files
    items = sorted(
        [
            f
            for f in directory.iterdir()
            if (f.is_file() and f.suffix == ".py" and f.name != "__init__.py")
            or (f.is_dir() and not f.name.startswith("__") and has_examples(f))
        ]
    )

    for i, path in enumerate(items):
        is_last = i == len(items) - 1
        connector = "└── " if is_last else "├── "

        print(f"{prefix}{connector}{path.name}")

        if path.is_dir():
            extension = "    " if is_last else "│   "
            print_tree(path, prefix + extension)


#: Environment variable with the password of the gateway agent (instead of --password)
PASSWORD_VARIABLE = "SPADE_LLM_GATEWAY_PASSWORD"


def _add_gateway_arguments(parser):
    parser.add_argument("--jid", required=True, help="JID of the gateway agent (an XMPP account of its own)")
    parser.add_argument(
        "--password", default=None, help=f"Password of the gateway agent (default: the variable {PASSWORD_VARIABLE})"
    )
    parser.add_argument("--xmpp-port", type=int, default=None, help="Port of the XMPP server (default: 5222)")
    parser.add_argument("--timeout", type=float, default=None, help="Seconds to wait for an answer (default: 120)")


def _password(parser, args):
    password = args.password or os.environ.get(PASSWORD_VARIABLE)
    if not password:
        parser.error(f"the password of the gateway is needed: --password or the variable {PASSWORD_VARIABLE}")
    return password


def _agents(values):
    """``jid`` or ``jid=description`` → dict JID → description."""
    agents = {}
    for value in values or []:
        jid, _, description = value.partition("=")
        agents[jid.strip()] = description.strip()
    return agents


def _gateway_kwargs(args):
    kwargs = {"timeout": args.timeout}
    if args.xmpp_port is not None:
        kwargs["xmpp_port"] = args.xmpp_port
    return kwargs


def mcp_serve(parser, args):
    from .protocols.mcp_server import serve_agents_mcp

    if not args.agent and not args.directory:
        parser.error("give the agents to expose (--agent) or --directory")
    asyncio.run(
        serve_agents_mcp(
            args.jid,
            _password(parser, args),
            agents=_agents(args.agent),
            directory=args.directory,
            transport=args.transport,
            host=args.host,
            port=args.port,
            name=args.name,
            **_gateway_kwargs(args),
        )
    )


def a2a_serve(parser, args):
    try:
        from .protocols.a2a import serve_agent_a2a
    except ImportError as e:
        parser.error(str(e))
    asyncio.run(
        serve_agent_a2a(
            args.jid,
            _password(parser, args),
            args.agent,
            host=args.host,
            port=args.port,
            url=args.url,
            **_gateway_kwargs(args),
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="SPADE_LLM - Extension for SPADE to integrate Large Language Models",
        prog="spade-llm",
    )

    parser.add_argument("--version", action="version", version=f"SPADE_LLM {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Info command
    subparsers.add_parser("info", help="Show SPADE_LLM information")

    # Example command
    subparsers.add_parser("examples", help="List available examples")

    # MCP server
    mcp_parser = subparsers.add_parser(
        "mcp-serve", help="Serve SPADE agents as the tools of an MCP server (through a gateway agent)"
    )
    _add_gateway_arguments(mcp_parser)
    mcp_parser.add_argument(
        "--agent",
        action="append",
        metavar="JID[=DESCRIPTION]",
        help="An agent exposed as a tool (repeat it for several agents)",
    )
    mcp_parser.add_argument(
        "--directory", action="store_true", help="Add tools to search and ask the agents of the directory"
    )
    mcp_parser.add_argument("--transport", choices=["stdio", "http"], default="stdio", help="MCP transport")
    mcp_parser.add_argument("--host", default="127.0.0.1", help="Host of the HTTP transport")
    mcp_parser.add_argument("--port", type=int, default=8000, help="Port of the HTTP transport")
    mcp_parser.add_argument("--name", default="spade-llm", help="Name of the MCP server")

    # A2A server
    a2a_parser = subparsers.add_parser(
        "a2a-serve", help="Serve a SPADE agent as an A2A agent (through a gateway agent; needs spade_llm[a2a])"
    )
    _add_gateway_arguments(a2a_parser)
    a2a_parser.add_argument("--agent", required=True, metavar="JID", help="The agent served")
    a2a_parser.add_argument("--host", default="127.0.0.1", help="Host to listen on")
    a2a_parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    a2a_parser.add_argument("--url", default=None, help="Public URL of the server (default: http://HOST:PORT/)")

    args = parser.parse_args()

    if args.command == "info":
        print(f"SPADE_LLM version {__version__}")
        print("Extension for SPADE to integrate Large Language Models in agents")
        print("Visit https://github.com/javipalanca/spade_llm for more information")
    elif args.command == "examples":
        examples_dir = pathlib.Path(__file__).parent.parent.resolve() / "examples"
        print(f"Available examples:\n{examples_dir.name}/")
        print_tree(examples_dir)
    elif args.command in ("mcp-serve", "a2a-serve"):
        try:
            (mcp_serve if args.command == "mcp-serve" else a2a_serve)(parser, args)
        except KeyboardInterrupt:  # Ctrl+C stops the server
            pass
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

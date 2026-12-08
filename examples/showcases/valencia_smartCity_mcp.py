"""
Valencia Smart City Assistant

An LLM agent with access to real-time Valencia city data via MCP:
- Weather forecasts
- Traffic conditions
- Valenbisi bike availability
- Air quality

Needs uv (https://docs.astral.sh/uv/getting-started/installation/).

Run it::

    python examples/showcases/valencia_smartCity_mcp.py --model openai/gpt-4o-mini

The Valencia Smart City MCP server runs automatically from GitHub (with uv).
Give --mcp-path (or VALENCIA_MCP_PATH) to use a local clone instead.
"""

import os

import spade
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from showcase_utils import make_provider, parse_args

from spade_llm.agent import ChatAgent, LLMAgent
from spade_llm.mcp import StdioServerConfig

console = Console()


def add_options(parser):
    parser.add_argument(
        "--mcp-path",
        default=os.environ.get("VALENCIA_MCP_PATH"),
        help="local clone of valencia_smart_city_mcp.py (default: VALENCIA_MCP_PATH, or run it from GitHub)",
    )


async def main(args):
    local_mcp_path = args.mcp_path
    console.print("\n")
    console.print(
        Panel(
            "[bold cyan]Valencia Smart City Assistant[/bold cyan]\n[bold]Powered by MCP & SPADE[/bold]",
            box=box.DOUBLE,
            border_style="cyan",
        )
    )

    llm_jid = "llm_agent@localhost"
    llm_password = "llm_pass"

    # Valencia Smart City MCP server configuration
    console.print("\n[cyan]MCP Server Configuration[/cyan]")

    if not local_mcp_path:
        # Option 1: Run directly from GitHub (recommended)
        valencia_mcp = StdioServerConfig(
            name="ValenciaSmart",
            command="uv",
            args=[
                "run",
                "https://raw.githubusercontent.com/olafmeneses/SmartCityMCP/refs/heads/master/valencia_smart_city_mcp.py",
            ],
            cache_tools=True,
        )
        console.print("   [green]✓[/green] Valencia Smart City MCP configured (running from GitHub)")
        console.print("   [dim]Note: First run downloads dependencies automatically[/dim]")
    else:
        # Option 2: Run from local clone
        # For users who prefer to clone the repository manually:
        # git clone https://github.com/olafmeneses/SmartCityMCP.git
        valencia_mcp = StdioServerConfig(
            name="ValenciaSmart", command="uv", args=["run", local_mcp_path], cache_tools=True
        )
        console.print(f"   [green]✓[/green] Valencia Smart City MCP configured (running from {local_mcp_path})")

    # Create provider
    console.print("\n[cyan]Initializing LLM Provider...[/cyan]")
    provider = make_provider(args)
    console.print(f"   [green]✓[/green] Provider ready: {args.model}")

    # Create LLM agent with MCP
    console.print("\n[cyan]Starting agents...[/cyan]")
    llm_agent = LLMAgent(
        jid=llm_jid,
        password=llm_password,
        provider=provider,
        system_prompt="You are a helpful assistant with access to Valencia city data tools. Provide weather, traffic, bike availability, air quality, and city info.",
        mcp_servers=[valencia_mcp],
    )

    await llm_agent.start()
    console.print(f"   [green]✓[/green] LLM agent started: {llm_jid}")

    # Human agent setup
    human_jid = "human@localhost"
    human_password = "human_pass"

    # Rich console display callback with markdown support
    def display_response(message: str, sender: str):
        console.print("\n")
        console.print(
            Panel(
                Markdown(message),
                title="[bold green]Valencia Smart Assistant[/bold green]",
                border_style="green",
                box=box.ROUNDED,
            )
        )

    chat = ChatAgent(
        jid=human_jid, password=human_password, target_agent_jid=llm_jid, display_callback=display_response
    )

    await chat.start()
    console.print(f"   [green]✓[/green] Chat agent started: {human_jid}")

    console.print("\n")
    console.print(
        Panel(
            "[bold green]System Ready[/bold green]\n\n"
            "[yellow]Ask about:[/yellow]\n"
            "  • Valencia weather conditions\n"
            "  • Traffic information\n"
            "  • Bike station availability\n"
            "  • Air quality monitoring\n"
            "  • City data and services\n\n"
            "[dim]Type 'exit' to quit[/dim]",
            border_style="green",
            box=box.ROUNDED,
        )
    )

    # Run interactive chat with custom prompt
    try:
        await chat.run_interactive(
            input_prompt="> ",
            exit_command="exit",
            response_timeout=60.0,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
    finally:
        # Cleanup
        console.print("\n[cyan]Cleaning up...[/cyan]")
        await chat.stop()
        console.print("   [green]✓[/green] Chat agent stopped")
        await llm_agent.stop()
        console.print("   [green]✓[/green] LLM agent stopped")
        console.print("\n[bold green]Demo completed[/bold green]\n")


if __name__ == "__main__":
    spade.run(main(parse_args(add_options)), embedded_xmpp_server=True)

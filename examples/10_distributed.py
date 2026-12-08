"""
10 · Distributed: agents in different processes or machines.

The agents only need to reach the same XMPP server. This example runs each
agent in its own process; the same commands work on different machines.

All on this machine (an embedded XMPP server, the assistant in a second process)::

    python examples/10_distributed.py

On several machines (``server.example.org`` resolves to the first one)::

    # machine 1: the XMPP server, for the domain server.example.org
    spade run --host server.example.org
    # machine 2: the assistant
    python examples/10_distributed.py --role assistant --domain server.example.org
    # machine 3: the user
    python examples/10_distributed.py --role user --domain server.example.org
"""

import argparse
import asyncio
import sys

import spade
from example_utils import add_model_argument, make_provider, quiet, use_model

from spade_llm import ChatAgent, LLMAgent, tool, tool_call


@tool
def machine_info() -> dict:
    """Information about the machine the assistant runs on."""
    import os
    import platform

    return {"host": platform.node(), "process": os.getpid(), "python": platform.python_version()}


async def run_assistant(domain: str, port: int) -> None:
    provider = make_provider(
        [tool_call("machine_info"), "I am running on another process, with my own Python and my own LLM."],
        default="I am here, on my own process.",
    )
    assistant = LLMAgent(
        f"assistant@{domain}",
        "secret",
        provider=provider,
        tools=[machine_info],
        system_prompt="You are an assistant. Use machine_info when asked where you run.",
        port=port,
    )
    await assistant.start()
    print("READY", flush=True)  # the user process waits for this line
    await spade.wait_until_finished(assistant)


async def run_user(domain: str, port: int, questions) -> None:
    user = ChatAgent(
        f"user@{domain}", "secret", target_agent_jid=f"assistant@{domain}", display_callback=quiet, port=port
    )
    await user.start()
    for question in questions:
        print(f"user      > {question}")
        print(f"assistant > {await user.ask(question, timeout=60)}")
    await user.stop()


async def wait_until_ready(child: asyncio.subprocess.Process) -> None:
    """Wait for the READY line of the assistant process."""
    while True:
        line = await child.stdout.readline()
        if not line:
            raise RuntimeError("The assistant process did not start")
        if line.strip() == b"READY":
            return


async def run_all(port: int) -> None:
    """The assistant in a child process, the user here; both through the XMPP server."""
    child = await asyncio.create_subprocess_exec(
        sys.executable, __file__, "--role", "assistant", "--port", str(port), stdout=asyncio.subprocess.PIPE
    )
    try:
        await asyncio.wait_for(wait_until_ready(child), 120)
        await run_user("localhost", port, ["Where are you running?", "Thanks!"])
    finally:
        child.terminate()
        await child.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=["all", "assistant", "user"], default="all")
    parser.add_argument("--domain", default="localhost", help="XMPP domain (the host of the XMPP server)")
    parser.add_argument("--port", type=int, default=5222, help="client port of the XMPP server")
    add_model_argument(parser)
    args = parser.parse_args()
    use_model(args.model, args.base_url, announce=args.role != "assistant")

    if args.role == "assistant":
        spade.run(run_assistant(args.domain, args.port))
    elif args.role == "user":
        spade.run(run_user(args.domain, args.port, ["Where are you running?", "Thanks!"]))
    else:
        spade.run(run_all(args.port), embedded_xmpp_server=True, xmpp_server_options={"client_port": args.port})


if __name__ == "__main__":
    main()

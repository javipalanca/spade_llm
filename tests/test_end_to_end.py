"""
End-to-end: real SPADE agents on an embedded XMPP server (PyJabber).

A ChatAgent talks with an LLMAgent (with a scripted provider): the conversation
keeps its memory, the answers are streamed, and a tool that needs approval
interrupts the conversation until the user answers. Each scenario runs in its
own process, as a SPADE program.
"""

import json
import socket
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.slow


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def run_program(tmp_path, source: str, timeout: float = 240, attempts: int = 3) -> dict:
    # The ports are free when chosen, but another process may take them before the
    # embedded server listens (it happens on macOS runners): then try other ports.
    for _ in range(attempts):
        result = _run_program_once(tmp_path, source, timeout)
        if "The embedded XMPP server could not start" not in result.stderr:
            break
    assert result.returncode == 0, result.stderr[-3000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


def _run_program_once(tmp_path, source: str, timeout: float) -> subprocess.CompletedProcess:
    client_port, server_port = free_port(), free_port()
    program = textwrap.dedent(source).replace("CLIENT_PORT", str(client_port))
    program += textwrap.dedent(
        f"""
        if __name__ == "__main__":
            import spade
            spade.run(
                main(),
                embedded_xmpp_server=True,
                xmpp_server_options={{"client_port": {client_port}, "server_port": {server_port}}},
            )
        """
    )
    # A file, not ``-c``: the processes of PyJabber may import the main module again
    script = tmp_path / "program.py"
    script.write_text(program, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=timeout, cwd=str(tmp_path)
    )


def test_chat_with_memory_streaming_and_approval(tmp_path):
    result = run_program(
        tmp_path,
        """
        import json
        from spade_llm import ChatAgent, LLMAgent, ScriptedProvider, tool, tool_call

        deleted = []

        @tool(requires_approval=True)
        def delete_file(path: str) -> str:
            \"\"\"Delete a file.\"\"\"
            deleted.append(path)
            return f"{path} deleted"

        def remember_name(messages, tools):
            said = " ".join(m["content"] or "" for m in messages if m["role"] == "user")
            return "Your name is Ana" if "I am Ana" in said else "I do not know your name"

        provider = ScriptedProvider(
            ["Hello Ana, nice to meet you", remember_name, tool_call("delete_file", path="a.txt"), "Done: a.txt deleted"]
        )

        async def main():
            assistant = LLMAgent(
                "assistant@localhost", "pwd", provider=provider, tools=[delete_file],
                stream=True, stream_interval=0, port=CLIENT_PORT,
            )
            chunks, answers = [], []
            chat = ChatAgent(
                "user@localhost", "pwd", target_agent_jid="assistant@localhost", port=CLIENT_PORT,
                on_stream_chunk=lambda text, sender: chunks.append(text),
                display_callback=lambda body, sender: answers.append(body),
            )
            # The embedded server may take a while to start on slow CI machines
            await assistant.start(timeout=60)
            await chat.start(timeout=60)

            replies = [await chat.ask("I am Ana", timeout=60), await chat.ask("What is my name?", timeout=60)]
            question = await chat.ask("Delete a.txt", timeout=60)
            pending = chat.pending_question
            deleted_before = list(deleted)
            replies.append(await chat.ask("yes", timeout=60))

            print("RESULT " + json.dumps({
                "replies": replies,
                "question": question,
                "pending": list(pending) if pending else None,
                "deleted_before": deleted_before,
                "deleted": deleted,
                "chunks": chunks,
                "answers": answers,
                "llm_calls": assistant.get_usage().llm_calls,
            }))
            await chat.stop()
            await assistant.stop()
        """,
    )

    assert result["replies"] == ["Hello Ana, nice to meet you", "Your name is Ana", "Done: a.txt deleted"]
    # The tool waited for the approval of the user
    assert "delete_file" in result["question"] and "yes" in result["question"]
    assert result["pending"][0].startswith("assistant@localhost")
    assert result["pending"][1].startswith("interrupt-")
    assert result["deleted_before"] == []
    assert result["deleted"] == ["a.txt"]
    # The answers were streamed word by word before they arrived complete
    assert "".join(result["chunks"]).startswith("Hello Ana, nice to meet you")
    assert len(result["chunks"]) > 3
    assert result["answers"][-1] == "Done: a.txt deleted"
    assert result["llm_calls"] == 4


def test_multi_agent_patterns(tmp_path):
    result = run_program(
        tmp_path,
        """
        import json
        from spade_llm import (
            AgentTool, ChatAgent, CoordinatorAgent, HandoffTool, LLMAgent, ScriptedProvider, discovery_tools,
            tool_call,
        )

        def translate(messages, tools):
            return "EN: " + [m["content"] for m in messages if m["role"] == "user"][-1]

        def billing_answer(messages, tools):
            said = [m["content"] for m in messages if m["role"] == "user"]
            return f"billing knows: {' | '.join(said)}"

        async def main():
            translator = LLMAgent(
                "translator@localhost", "pwd", provider=ScriptedProvider([], default=translate), port=CLIENT_PORT,
                description="Translates Spanish to English", skills=["translation"], directory=True,
            )
            assistant = LLMAgent(
                "assistant@localhost", "pwd", port=CLIENT_PORT, tools=[AgentTool("translator@localhost")],
                provider=ScriptedProvider([tool_call("ask_translator", message="hola"), "Done"]),
            )
            coordinator = CoordinatorAgent(
                "coordinator@localhost", "pwd", port=CLIENT_PORT, discover_subagents=True,
                provider=ScriptedProvider([
                    tool_call("send_to_agents_parallel", tasks=[
                        {"agent_id": "translator@localhost", "message": "uno"},
                        {"agent_id": "translator@localhost", "message": "dos"},
                    ]),
                    lambda messages, tools: messages[-1]["content"],
                ]),
            )
            finder = LLMAgent(
                "finder@localhost", "pwd", port=CLIENT_PORT, tools=discovery_tools(timeout=30),
                provider=ScriptedProvider([
                    tool_call("find_agents", skill="translation"),
                    tool_call("ask_agent", agent="translator@localhost", message="adios"),
                    lambda messages, tools: messages[-1]["content"],
                ]),
            )
            billing = LLMAgent("billing@localhost", "pwd", port=CLIENT_PORT, provider=ScriptedProvider([], default=billing_answer))
            triage = LLMAgent(
                "triage@localhost", "pwd", port=CLIENT_PORT, tools=[HandoffTool("billing@localhost")],
                provider=ScriptedProvider(["Hi", tool_call("transfer_to_billing", note="refund")]),
            )
            agents = [translator, assistant, coordinator, finder, billing, triage]
            for agent in agents:
                await agent.start(timeout=60)
            chats = {}
            for name in ("assistant", "coordinator", "finder", "triage"):
                chats[name] = ChatAgent(f"user-{name}@localhost", "pwd", target_agent_jid=f"{name}@localhost", port=CLIENT_PORT, display_callback=lambda *a: None)
                await chats[name].start(timeout=60)

            result = {
                "assistant": await chats["assistant"].ask("Translate hola", timeout=60),
                "direct": await assistant.ask_agent("translator@localhost", "buenos dias", timeout=60),
                "coordinator": await chats["coordinator"].ask("Translate uno and dos", timeout=60),
                "finder": await chats["finder"].ask("Translate adios", timeout=60),
                "cards": [card.jid for card in await assistant.find_agents()],
                "handoff": [
                    await chats["triage"].ask("hello", timeout=60),
                    await chats["triage"].ask("I want a refund", timeout=60),
                    await chats["triage"].ask("thanks", timeout=60),
                ],
                "target": str(chats["triage"].target_agent_jid),
            }
            print("RESULT " + json.dumps(result))
            for agent in list(chats.values()) + agents:
                await agent.stop()
        """,
    )

    assert result["assistant"] == "Done"
    assert result["direct"] == "EN: buenos dias"
    assert (
        result["coordinator"]
        == "Response from translator@localhost: EN: uno\n\nResponse from translator@localhost: EN: dos"
    )
    assert result["finder"] == "EN: adios"
    assert result["cards"] == ["translator@localhost"]
    assert result["handoff"] == [
        "Hi",
        "billing knows: hello | I want a refund",
        "billing knows: hello | I want a refund | thanks",
    ]
    assert result["target"] == "billing@localhost"


def test_workflow_agent(tmp_path):
    result = run_program(
        tmp_path,
        f"""
        import json
        from spade_llm import (
            AgentStep, ChatAgent, HumanStep, LLMAgent, Loop, Route, ScriptedProvider, Sequential, Workflow,
            WorkflowAgent,
        )
        from spade_llm.persistence import SQLiteConversationStore

        def write(messages, tools):
            asked = [m["content"] for m in messages if m["role"] == "user"]
            return f"draft {{len(asked)}} of {{asked[0]}}"

        def review(messages, tools):
            text = messages[-1]["content"]
            return "APPROVED" if "draft 2" in text else "needs work"

        def build(store):
            return Workflow(
                AgentStep("researcher@localhost", name="notes"),
                Loop(
                    Sequential(
                        AgentStep("writer@localhost", prompt="Write with {{notes}}. Review: {{output}}", name="draft"),
                        AgentStep("critic@localhost", prompt="Review: {{draft}}", name="review"),
                    ),
                    until=lambda ctx: "APPROVED" in ctx.state["review"],
                    max_iterations=3,
                ),
                HumanStep("Publish {{draft}}?", kind="approval", name="approved"),
                Route(lambda ctx: ctx.state["approved"], {{True: lambda ctx: "PUBLISHED " + ctx.state["draft"], False: lambda: "DISCARDED"}}),
                name="blog",
                store=store,
            )

        async def main():
            store = SQLiteConversationStore(r"{tmp_path / "workflows.db"}")
            agents = [
                LLMAgent("researcher@localhost", "pwd", port=CLIENT_PORT, provider=ScriptedProvider([], default=lambda m, t: "notes on " + m[-1]["content"])),
                LLMAgent("writer@localhost", "pwd", port=CLIENT_PORT, provider=ScriptedProvider([], default=write)),
                LLMAgent("critic@localhost", "pwd", port=CLIENT_PORT, provider=ScriptedProvider([], default=review)),
            ]
            flow = WorkflowAgent("blog@localhost", "pwd", build(store), port=CLIENT_PORT)
            for agent in agents + [flow]:
                await agent.start(timeout=60)
            user = ChatAgent("user@localhost", "pwd", target_agent_jid="blog@localhost", port=CLIENT_PORT, display_callback=lambda *a: None)
            await user.start(timeout=60)

            question = await user.ask("agents", timeout=60)
            answer = await user.ask("yes", timeout=60)

            # A restart while the run waits for the approval
            user.new_conversation()
            second_question = await user.ask("xmpp", timeout=60)
            await flow.stop()
            flow = WorkflowAgent("blog@localhost", "pwd", build(store), port=CLIENT_PORT)
            await flow.start(timeout=60)
            after_restart = await user.ask("no", timeout=60)

            runs = await flow.workflow.list_runs()
            print("RESULT " + json.dumps({{
                "question": question,
                "answer": answer,
                "second_question": second_question,
                "after_restart": after_restart,
                "statuses": sorted(run["status"] for run in runs),
                "iterations": sorted(run["state"]["loop_iterations"] for run in runs),
            }}))
            for agent in [user, flow] + agents:
                await agent.stop()
            await store.close()
        """,
    )

    assert "Publish draft 2 of Write with notes on agents." in result["question"]
    assert result["answer"].startswith("PUBLISHED draft 2 of Write with notes on agents.")
    assert "Publish draft 2 of Write with notes on xmpp." in result["second_question"]
    assert result["after_restart"] == "DISCARDED"
    assert result["statuses"] == ["completed", "completed"]
    assert result["iterations"] == [2, 2]


def test_protocols_mcp_and_a2a(tmp_path):
    pytest.importorskip("a2a")
    result = run_program(
        tmp_path,
        """
        import json
        import socket
        from spade_llm import LLMAgent, ScriptedProvider, tool_call
        from spade_llm.protocols import GatewayAgent, create_mcp_server
        from spade_llm.protocols.a2a import A2AAgentTool, A2AProxyAgent, A2AServer, RemoteA2AAgent

        def free_port():
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                return s.getsockname()[1]

        def remember(messages, tools):
            return "knows: " + " | ".join(m["content"] for m in messages if m["role"] == "user")

        def text(result):
            if isinstance(result, tuple):
                result = result[0]
            return "".join(block.text for block in getattr(result, "content", result))

        async def main():
            memory = LLMAgent(
                "memory@localhost", "pwd", port=CLIENT_PORT, provider=ScriptedProvider([], default=remember),
                description="Remembers what it is told", skills=["memory"], directory=True,
            )
            gateway = GatewayAgent("gateway@localhost", "pwd", port=CLIENT_PORT, timeout=60)
            await memory.start(timeout=60)
            await gateway.start(timeout=60)

            mcp = create_mcp_server(gateway, ["memory@localhost"], directory=True)
            server = A2AServer(gateway, "memory@localhost", port=free_port())
            await server.start()
            remote = RemoteA2AAgent(server.url)
            tool = await A2AAgentTool.from_url(server.url)
            proxy = A2AProxyAgent("proxy@localhost", "pwd", url=server.url, port=CLIENT_PORT, directory=True)
            asker = LLMAgent(
                "asker@localhost", "pwd", port=CLIENT_PORT, tools=[tool],
                provider=ScriptedProvider([tool_call(tool.name, message="via tool"), lambda m, t: m[-1]["content"]]),
            )
            await proxy.start(timeout=60)
            await asker.start(timeout=60)

            result = {
                "mcp": [
                    text(await mcp.call_tool("ask_memory", {"message": "a", "conversation_id": "c1"})),
                    text(await mcp.call_tool("ask_memory", {"message": "b", "conversation_id": "c1"})),
                ],
                "find": text(await mcp.call_tool("find_agents", {"skill": "memory"})),
                "card": (await remote.get_card()).description,
                "a2a": [await remote.send("x", "k"), await remote.send("y", "k")],
                "tool": [tool.name, await gateway.ask("asker@localhost", "go")],
                "proxy": [await gateway.ask("proxy@localhost", "p1", "t"), await gateway.ask("proxy@localhost", "p2", "t")],
                "proxy_card": (await gateway.get_card("proxy@localhost")).metadata,
            }
            print("RESULT " + json.dumps(result))
            await server.stop()
            for agent in (asker, proxy, gateway, memory):
                await agent.stop()
        """,
    )

    assert result["mcp"] == ["knows: a", "knows: a | b"]
    assert result["find"] == "memory@localhost (memory) - Remembers what it is told - skills: memory"
    assert result["card"] == "Remembers what it is told"
    assert result["a2a"] == ["knows: x", "knows: x | y"]
    assert result["tool"] == ["ask_memory", "knows: via tool"]
    assert result["proxy"] == ["knows: p1", "knows: p1 | p2"]
    assert list(result["proxy_card"]) == ["a2a_url"]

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


def run_program(tmp_path, source: str, timeout: float = 240) -> dict:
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
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=timeout, cwd=str(tmp_path)
    )
    assert result.returncode == 0, result.stderr[-3000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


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

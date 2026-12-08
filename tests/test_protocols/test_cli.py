"""The commands ``spade-llm mcp-serve`` and ``spade-llm a2a-serve``."""

import sys

import pytest

from spade_llm import __main__ as cli


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["spade-llm", *args])
    cli.main()


@pytest.fixture
def served(monkeypatch):
    """The calls to the functions that serve (instead of serving)."""
    calls = []

    async def serve_agents_mcp(*args, **kwargs):
        calls.append(("mcp", args, kwargs))

    async def serve_agent_a2a(*args, **kwargs):
        calls.append(("a2a", args, kwargs))

    monkeypatch.setattr("spade_llm.protocols.mcp_server.serve_agents_mcp", serve_agents_mcp)
    monkeypatch.setattr("spade_llm.protocols.a2a.serve_agent_a2a", serve_agent_a2a)
    monkeypatch.delenv(cli.PASSWORD_VARIABLE, raising=False)
    return calls


class TestMcpServe:
    def test_agents_and_options(self, monkeypatch, served):
        run(
            monkeypatch,
            "mcp-serve",
            "--jid", "gw@localhost",
            "--password", "pwd",
            "--agent", "a@localhost=Agent A",
            "--agent", "b@localhost",
            "--transport", "http",
            "--port", "9000",
            "--xmpp-port", "5223",
            "--timeout", "30",
        )  # fmt: skip

        ((kind, args, kwargs),) = served
        assert (kind, args) == ("mcp", ("gw@localhost", "pwd"))
        assert kwargs == {
            "agents": {"a@localhost": "Agent A", "b@localhost": ""},
            "directory": False,
            "transport": "http",
            "host": "127.0.0.1",
            "port": 9000,
            "name": "spade-llm",
            "timeout": 30.0,
            "xmpp_port": 5223,
        }

    def test_the_password_from_the_environment(self, monkeypatch, served):
        monkeypatch.setenv(cli.PASSWORD_VARIABLE, "secret")

        run(monkeypatch, "mcp-serve", "--jid", "gw@localhost", "--directory")

        ((_, args, kwargs),) = served
        assert args == ("gw@localhost", "secret")
        assert kwargs["directory"] and kwargs["agents"] == {} and kwargs["transport"] == "stdio"
        assert "xmpp_port" not in kwargs

    def test_without_password(self, monkeypatch, served, capsys):
        with pytest.raises(SystemExit):
            run(monkeypatch, "mcp-serve", "--jid", "gw@localhost", "--agent", "a@localhost")
        assert cli.PASSWORD_VARIABLE in capsys.readouterr().err
        assert served == []

    def test_without_agents(self, monkeypatch, served, capsys):
        with pytest.raises(SystemExit):
            run(monkeypatch, "mcp-serve", "--jid", "gw@localhost", "--password", "pwd")
        assert "--agent" in capsys.readouterr().err

    def test_ctrl_c_stops_quietly(self, monkeypatch, served):
        async def interrupted(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr("spade_llm.protocols.mcp_server.serve_agents_mcp", interrupted)

        run(monkeypatch, "mcp-serve", "--jid", "gw@localhost", "--password", "pwd", "--directory")


class TestA2AServe:
    def test_options(self, monkeypatch, served):
        run(
            monkeypatch,
            "a2a-serve",
            "--jid", "gw@localhost",
            "--password", "pwd",
            "--agent", "a@localhost",
            "--port", "9999",
            "--url", "https://public.example/a/",
        )  # fmt: skip

        ((kind, args, kwargs),) = served
        assert (kind, args) == ("a2a", ("gw@localhost", "pwd", "a@localhost"))
        assert kwargs == {
            "host": "127.0.0.1",
            "port": 9999,
            "url": "https://public.example/a/",
            "timeout": None,
        }

    def test_the_agent_is_required(self, monkeypatch, served):
        with pytest.raises(SystemExit):
            run(monkeypatch, "a2a-serve", "--jid", "gw@localhost", "--password", "pwd")

# Testing agents

LLM agents can be tested without an LLM: `ScriptedProvider` returns a script of answers
in order, as an LLM would.

```python
from spade_llm import LLMAgent, ScriptedProvider, tool, tool_call

@tool
def get_weather(city: str) -> str:
    """Get the weather of a city."""
    return "sunny"

provider = ScriptedProvider([
    tool_call("get_weather", city="Valencia"),   # first LLM call: a tool call
    "It is sunny in Valencia.",                  # second: the answer
])
agent = LLMAgent("assistant@localhost", "password", provider=provider, tools=[get_weather])
```

Each response of the script can be:

- a string: the text answer;
- `tool_call(name, **arguments)` or a list of them (parallel tool calls);
- a Pydantic model instance: structured output;
- a dict as returned by providers (`text`, `tool_calls`, `usage`, `cost`...);
- a function `(messages, tools) -> response` (sync or async), for answers that depend
  on the prompt.

When the script is exhausted, `default` is used (`"OK"`, or a function). The prompts
received are in `provider.calls` (`messages`, `tools`, `output_schema`, `conversation_id`),
so tests can check what the LLM was asked. It streams word by word (`stream_delay`
seconds between words).

## Testing the behaviour without XMPP

`LLMBehaviour` can be run with a mocked `send`:

```python
from unittest.mock import AsyncMock
from spade.message import Message
from spade_llm.behaviour import LLMBehaviour

async def test_weather():
    behaviour = LLMBehaviour(llm_provider=provider, tools=[get_weather])
    behaviour.send = AsyncMock()
    msg = Message(to="assistant@localhost", sender="user@localhost", body="Weather?", thread="t1")
    msg.set_metadata("message_type", "llm")
    behaviour.receive = AsyncMock(return_value=msg)

    await behaviour.run()
    await behaviour.wait_pending()   # messages are processed in tasks

    assert behaviour.send.call_args.args[0].body == "It is sunny in Valencia."
```

## End-to-end with real agents

`spade.run(main(), embedded_xmpp_server=True)` starts an XMPP server in the process, so
a test can run real agents (see `tests/test_end_to_end.py`). `ChatAgent.ask()` sends a
message and returns the answer:

```python
chat = ChatAgent("user@localhost", "password", target_agent_jid="assistant@localhost")
await chat.start()
assert await chat.ask("Weather in Valencia?") == "It is sunny in Valencia."
```

Tools made with `@tool` can also be called directly: `get_weather("Valencia")`.

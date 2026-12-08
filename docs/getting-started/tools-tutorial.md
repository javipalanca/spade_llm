# Custom Tools Tutorial

In this tutorial, you'll learn how to create and use custom tools with your SPADE-LLM agents. Tools enable your agents to perform actions beyond text generation, such as retrieving data, performing calculations, or interacting with external services.

## What are Tools?

Tools are Python functions that your LLM agent can call to perform specific tasks. When the LLM needs to execute an action, it can:

1. **Identify** which tool to use
2. **Extract** the required parameters
3. **Execute** the tool function
4. **Use** the results to generate a response

## Prerequisites

- Complete the [First Agent Tutorial](first-agent.md)
- Basic understanding of Python functions and type hints
- SPADE-LLM installed with all dependencies
- Access to an LLM provider that supports function calling

## Step 1: Your First Tool with `@tool`

The `@tool` decorator turns a plain Python function into a tool. You don't write any
schema: SPADE-LLM builds it for you.

- The **type hints** of the parameters become the JSON schema the LLM sees.
- The **docstring** gives the description of the tool, and its `Args:` section the
  description of each parameter.

```python
from datetime import datetime

from spade_llm import tool


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def get_weather(city: str) -> str:
    """
    Get the weather of a city.

    Args:
        city: Name of the city, e.g. "Madrid" or "London".
    """
    weather_data = {
        "madrid": "22°C, sunny",
        "london": "15°C, cloudy",
        "new york": "18°C, rainy",
        "tokyo": "25°C, clear",
    }
    return weather_data.get(city.lower(), f"No weather data available for {city}")
```

You can look at the schema that will be sent to the LLM:

```python
print(get_weather.to_openai_tool())
```

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get the weather of a city.",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string", "description": "Name of the city, e.g. \"Madrid\" or \"London\"."}
      },
      "required": ["city"]
    },
    "strict": false
  }
}
```

The decorated function can still be called directly (`get_weather("Madrid")`), which is
handy in tests. Async functions work the same way.

Now give the tools to an agent with `tools=[...]`:

```python
import getpass

import spade

from spade_llm import ChatAgent, LLMAgent, LLMProvider


async def main():
    xmpp_server = input("XMPP server domain (default: localhost): ") or "localhost"

    provider = LLMProvider(
        model="ollama/qwen2.5:7b",  # Or any model that supports function calling
        temperature=0.7,
    )

    llm_agent = LLMAgent(
        jid=f"tool_assistant@{xmpp_server}",
        password=getpass.getpass("LLM agent password: "),
        provider=provider,
        system_prompt="You are a helpful assistant. Use the tools when they help.",
        tools=[get_current_time, get_weather],
    )

    chat_agent = ChatAgent(
        jid=f"user@{xmpp_server}",
        password=getpass.getpass("Chat agent password: "),
        target_agent_jid=f"tool_assistant@{xmpp_server}",
    )

    await llm_agent.start()
    await chat_agent.start()

    print("Try: 'What time is it?' or 'What's the weather in Madrid?'")
    print("Type 'exit' to quit\n")
    try:
        await chat_agent.run_interactive()
    finally:
        await chat_agent.stop()
        await llm_agent.stop()


if __name__ == "__main__":
    spade.run(main())
```

The system prompt does not need to list the tools: the LLM already receives their names,
descriptions and parameters.

## Step 2: Types and Validation

Use richer type hints and the schema gets richer too. Default values make a parameter
optional, and `Literal` restricts it to a few values:

```python
from typing import Literal


@tool
def get_temperature(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
    """
    Get the current temperature of a city.

    Args:
        city: Name of the city.
        unit: Unit of the temperature.
    """
    celsius = {"madrid": 22, "london": 15}.get(city.lower(), 20)
    value = celsius if unit == "celsius" else round(celsius * 9 / 5 + 32)
    return {"city": city, "temperature": value, "unit": unit}
```

Results that are not strings (like this `dict`) are sent to the LLM as JSON.

For structured arguments, use a Pydantic model. `Field` adds descriptions and limits:

```python
from pydantic import BaseModel, Field


class Reminder(BaseModel):
    title: str = Field(description="What to remember")
    minutes: int = Field(ge=1, le=1440, description="Minutes from now (1-1440)")
    priority: Literal["low", "medium", "high"] = "medium"


@tool
async def create_reminder(reminder: Reminder) -> str:
    """Create a reminder."""
    return f"Reminder '{reminder.title}' set in {reminder.minutes} minutes ({reminder.priority})"
```

The arguments the LLM sends are **validated and converted** before your function is
called. If they are wrong, your code is not run: the LLM gets the error and can call the
tool again with valid arguments. For example, with `minutes=0` the LLM receives:

```json
{"error": "Error executing tool create_reminder: Invalid arguments for create_reminder: reminder.minutes: Input should be greater than or equal to 1"}
```

The decorator also takes options:

```python
@tool(name="weather", description="Weather of a city", strict=True, requires_approval=False)
def get_weather(city: str) -> str: ...
```

- `name` and `description` replace the function name and the docstring.
- `strict=True` rejects arguments that the function does not declare.
- `requires_approval=True` makes a person approve each call before it runs
  (see [Tool approvals](../guides/human-in-the-loop.md#tool-approvals)).

## Step 3: State with `ToolContext`

Tools often need to remember something between calls. Instead of a global dictionary
(shared by every user of the agent), add a parameter typed `ToolContext`. It is not part
of the schema, so the LLM never sees it. The agent fills it with the context of the call,
and `ctx.state` is a dictionary that belongs to the current conversation:

```python
from spade_llm import ToolContext, tool


@tool
def store_note(title: str, content: str, ctx: ToolContext) -> str:
    """
    Store a note for later.

    Args:
        title: Title of the note.
        content: Content of the note.
    """
    notes = ctx.state.setdefault("notes", {})
    notes[title] = content
    return f"Note '{title}' stored"


@tool
def list_notes(ctx: ToolContext) -> dict:
    """List the notes stored in this conversation."""
    return ctx.state.get("notes", {})
```

Two users talking to the same agent get separate notes. The context also gives
`ctx.conversation_id`, `ctx.agent`, `ctx.message` (the message being answered) and
`ctx.history` (the conversation so far). See [Tool context](../guides/tools-system.md#tool-context).

## Step 4: Low-Level Tools with `LLMTool`

`@tool` covers almost every case. When the schema is only known at runtime (for example,
it comes from an external API description), create an `LLMTool` and give the JSON schema
yourself:

```python
from spade_llm import LLMTool


def greet_user(name: str) -> str:
    return f"Hello, {name}!"


greet_tool = LLMTool(
    name="greet_user",
    description="Greet a user by name",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "User's name"},
        },
        "required": ["name"],
    },
    func=greet_user,
)
```

`LLMTool` does not validate the arguments: the function receives what the LLM sends.

## Complete Example: Multi-Tool Agent

An assistant with a safe calculator, the weather and per-conversation notes:

```python
import ast
import getpass
import operator
from datetime import datetime

import spade

from spade_llm import ChatAgent, LLMAgent, LLMProvider, ToolContext, tool

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / % are allowed")


@tool
def calculate(expression: str) -> str:
    """
    Evaluate an arithmetic expression.

    Args:
        expression: Expression with numbers and + - * / %, e.g. "15 * 8 + 32".
    """
    try:
        return str(_evaluate(ast.parse(expression, mode="eval").body))
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return f"Math error: {e}"


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def get_weather(city: str) -> str:
    """
    Get the weather of a city.

    Args:
        city: Name of the city, e.g. "Madrid" or "London".
    """
    weather_data = {
        "madrid": "22°C, sunny with light clouds",
        "london": "15°C, cloudy with occasional rain",
        "new york": "18°C, rainy with strong winds",
        "tokyo": "25°C, clear skies",
        "paris": "19°C, partly cloudy",
        "rome": "26°C, sunny",
    }
    return weather_data.get(city.lower(), f"Weather data not available for {city}")


@tool
def store_note(title: str, content: str, ctx: ToolContext) -> str:
    """
    Store a note for later.

    Args:
        title: Title of the note.
        content: Content of the note.
    """
    notes = ctx.state.setdefault("notes", {})
    notes[title] = {"content": content, "stored": datetime.now().strftime("%H:%M:%S")}
    return f"Note '{title}' stored"


@tool
def retrieve_note(title: str, ctx: ToolContext) -> str:
    """
    Retrieve a stored note.

    Args:
        title: Title of the note.
    """
    note = ctx.state.get("notes", {}).get(title)
    if note is None:
        return f"No note found with title '{title}'"
    return f"{note['content']} (stored at {note['stored']})"


@tool
def list_notes(ctx: ToolContext) -> list:
    """List the titles of the stored notes."""
    return list(ctx.state.get("notes", {}))


async def main():
    xmpp_server = input("XMPP server domain (default: localhost): ") or "localhost"

    provider_type = input("Provider (openai/ollama): ").lower()
    if provider_type == "openai":
        provider = LLMProvider(
            model="gpt-5-nano",
            api_key=getpass.getpass("OpenAI API key: "),
        )
    else:
        model = input("Ollama model (default: qwen2.5:7b): ") or "qwen2.5:7b"
        provider = LLMProvider(model=f"ollama/{model}")

    llm_agent = LLMAgent(
        jid=f"multi_tool_agent@{xmpp_server}",
        password=getpass.getpass("LLM agent password: "),
        provider=provider,
        system_prompt=(
            "You are a helpful assistant. Use the tools when they help, "
            "and say briefly what you did."
        ),
        tools=[calculate, get_current_time, get_weather, store_note, retrieve_note, list_notes],
    )

    chat_agent = ChatAgent(
        jid=f"user@{xmpp_server}",
        password=getpass.getpass("Chat agent password: "),
        target_agent_jid=f"multi_tool_agent@{xmpp_server}",
    )

    await llm_agent.start()
    await chat_agent.start()

    print("Example queries:")
    print("• 'What time is it and what's the weather in Madrid?'")
    print("• 'Calculate 15 * 8 + 32 and store the result as a note'")
    print("• 'Show me all my notes'")
    print("Type 'exit' to quit\n")
    try:
        await chat_agent.run_interactive()
    finally:
        await chat_agent.stop()
        await llm_agent.stop()


if __name__ == "__main__":
    spade.run(main())
```

A runnable version without an LLM (scripted answers) is in
[`examples/02_tools.py`](https://github.com/javipalanca/spade_llm/blob/main/examples/02_tools.py).

## Best Practices

### 1. Tool Design
- Keep tools focused on a single responsibility
- Use clear, descriptive function names: they are the tool names the LLM sees
- Return errors as results (like `calculate` does) so the LLM can react to them
- Keep per-conversation data in `ctx.state`, not in global variables

### 2. Type Hints and Docstrings
- Type every parameter: the type hints are the schema
- Describe the tool and every parameter in the docstring, with examples of valid values
- Use `Literal`, defaults and Pydantic models with `Field` limits to restrict arguments
- Use `requires_approval=True` for tools with side effects that a person should check

## Next Steps

Now that you understand custom tools, explore:

1. **[Advanced Agent Tutorial](advanced-agent.md)** - Multi-agent workflows with tools
2. **[Tools System Guide](../guides/tools-system.md)** - Tool context, parallel calls, RAG and LangChain tools
3. **[MCP Integration Guide](../guides/mcp.md)** - External service integration
4. **[API Reference](../reference/api/tools.md)** - Complete tools documentation

Custom tools are powerful building blocks that extend your agents' capabilities beyond text generation, enabling them to interact with the world and perform real tasks.

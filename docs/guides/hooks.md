# Hooks

Hooks are callbacks that run **before and after** each step of the agent: the whole
message, each LLM call and each tool call. With them you can log, measure, cache,
change requests and responses, enforce policies or answer without calling the LLM.

```mermaid
flowchart LR
    M[message] --> BA[before_agent] --> BM[before_model] --> LLM --> AM[after_model]
    AM -->|tool calls| BT[before_tool] --> T[tool] --> AT[after_tool] --> BM
    AM -->|answer| AA[after_agent] --> G[output guardrails] --> R[reply]
```

## Writing hooks

Subclass `AgentHooks` and override the methods you need (sync or async):

```python
from spade_llm import AgentHooks, LLMAgent

class Audit(AgentHooks):
    async def before_tool(self, ctx, tool, args):
        print(f"{ctx.conversation_id}: {tool.name}({args})")

    def after_model(self, ctx, response):
        usage = response.get("usage") or {}
        print("tokens:", usage.get("total_tokens"))

agent = LLMAgent("assistant@localhost", "password", provider=provider, hooks=[Audit()])
agent.add_hook(Other())   # or later
```

Any object with some of these methods works as a hook (no subclass needed).

| Method | Called | Return something to... |
|---|---|---|
| `before_agent(ctx)` | When a message arrives | Answer with that text, without calling the LLM |
| `after_agent(ctx, response)` | With the final answer | Replace the answer |
| `before_model(ctx, request)` | Before each LLM call | Use that response instead of calling the LLM |
| `after_model(ctx, response)` | After each LLM call | Replace the response |
| `before_tool(ctx, tool, args)` | Before each tool call | Use that result instead of running the tool |
| `after_tool(ctx, tool, args, result)` | After each tool call | Replace the result |

Rules:

- **`before_*`**: the hooks run in order; the first one that returns something
  (not `None`) wins and the step is skipped.
- **`after_*`**: all run in order, each receives the result of the previous one;
  returning `None` keeps it.
- `request` (`ModelRequest`) has `tools`, `output_schema` and `iteration`; changing
  them changes the LLM call (e.g. removing tools).
- A response of `before_model`/`after_model` is a dict like the providers return:
  `{"text": ..., "tool_calls": [...]}`.
- Output [guardrails](guardrails.md) run after `after_agent`.

## The context

`ctx` (`CallbackContext`) gives the hooks:

- `ctx.conversation_id`, `ctx.message` (the message being answered), `ctx.agent`;
- `ctx.history`: the messages of the conversation so far;
- `ctx.state`: a dict per conversation, shared with the tools (`ToolContext.state`)
  and saved with the conversation by a [conversation store](persistence.md).

## Examples

A cache that answers repeated questions without calling the LLM:

```python
class Cache(AgentHooks):
    def __init__(self):
        self.answers = {}

    def _question(self, ctx):
        return next(m["content"] for m in reversed(ctx.history) if m["role"] == "user")

    def before_model(self, ctx, request):
        if (answer := self.answers.get(self._question(ctx))) is not None:
            return {"text": answer, "tool_calls": []}

    def after_model(self, ctx, response):
        if response.get("text") and not response.get("tool_calls"):
            self.answers[self._question(ctx)] = response["text"]
```

A policy that stops some tool calls (the LLM receives the error and can explain it):

```python
class Policy(AgentHooks):
    def before_tool(self, ctx, tool, args):
        if tool.name == "transfer" and args.get("amount", 0) > 1000:
            return {"error": "Transfers above 1000 EUR are not allowed."}
```

A per-conversation budget:

```python
class Budget(AgentHooks):
    def before_agent(self, ctx):
        if ctx.agent.get_usage(ctx.conversation_id).total_tokens > 50_000:
            return "This conversation has used all its budget."
```

Hooks vs guardrails: guardrails are ready-made filters for the text that comes in and
goes out; hooks are the general mechanism, around every step.

See [`examples/05_hooks_and_guardrails.py`](https://github.com/javipalanca/spade_llm/blob/main/examples/05_hooks_and_guardrails.py)
and the [API reference](../reference/api/hooks.md).

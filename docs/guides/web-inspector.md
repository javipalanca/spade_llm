# LLM Inspector

With SPADE 4.3 or later, the [web interface](https://spadeagents.eu/docs/spade/guides/web/)
of every agent with an `LLMBehaviour` has an **LLM inspector** (`/spade/ext/llm/`). It
shows what the LLM does while it does it:

- the **model** (provider, model, temperature...), the system prompt and the settings of
  the behaviour;
- the **tools**, with their JSON schema, whether they need approval and how many times
  they were called; the **guardrails** and **hooks**;
- each **conversation step by step**: the messages, the LLM calls (model, tokens, cost,
  time, the tool calls it asked for), the tool calls with their arguments, result and
  time, the guardrails that blocked or changed a text, the questions to people and their
  answers, the handoffs and the answers sent;
- **what the LLM sees** in each conversation: its context, message by message;
- the **tokens and cost** of the agent and of each conversation;
- the **questions waiting for an answer** ([interrupts and approvals](human-in-the-loop.md)),
  which can be answered from the page.

![The trace of a conversation in the LLM inspector](../assets/images/llm-inspector.png)

The dashboard of the agent has a card with the model, conversations, LLM calls and
tokens, and the page of each `LLMBehaviour` shows the same summary.

## Try it

```bash
python examples/18_web_inspector.py
```

Open <http://localhost:10000/spade/ext/llm/>. A travel assistant answers a few messages:
it calls tools (one of them fails), a guardrail blocks a message, a payment needs
approval and a tool asks the user how many people will come. That question waits for an
answer: write it in the page and the conversation goes on.

## Turn it on

`LLMAgent` adds the inspector by itself. Start the web interface as usual:

```python
agent = LLMAgent("assistant@localhost", "secret", provider=provider, tools=[...])
await agent.start()
agent.web.start(hostname="localhost", port=10000)
```

An agent of your own with an `LLMBehaviour` gets it when the behaviour starts, so add
the behaviour before starting the web interface. The inspector shows every
`LLMBehaviour` of the agent (choose one at the top of the page).

`trace=False` (in `LLMAgent` or `LLMBehaviour`) turns it off: nothing is published and
the page is not added. With a SPADE older than 4.3 there is no inspector, and
everything else works as before.

!!! warning "Security"
    The web interface has no authentication: whoever opens it can read the
    conversations and answer the questions of the agent (as the person who was asked).
    Keep it on `localhost` (the default), or behind a proxy that asks who you are.

## Events

The inspector is built on the event bus of the agent (`agent.events`). An `LLMBehaviour`
publishes these events, which any code can read too (e.g. to send them elsewhere):

| Kind | When | Data |
|---|---|---|
| `llm.message` | A message to answer arrives | `sender`, `body` |
| `llm.guardrail` | A guardrail blocks, changes or warns about a text | `stage` (`input`, `output`), `guardrail`, `action`, `reason` |
| `llm.model.request` | The LLM is called | `model`, `iteration`, `tools`, `messages`, `structured`, `stream` |
| `llm.model.response` | The LLM answers (or a `before_model` hook does) | `text`, `structured`, `reasoning`, `tool_calls`, `input_tokens`, `output_tokens`, `cost`, `finish_reason`, `duration_ms`, `source` (`provider`, `hook`) |
| `llm.model.error` | The LLM call fails | `error`, `duration_ms` |
| `llm.tool.call` | A tool is called | `call`, `tool`, `arguments`, `iteration` |
| `llm.tool.result` | A tool returns | `call`, `tool`, `status` (`ok`, `error`, `interrupted`, `handoff`, `hook`), `result`, `duration_ms` |
| `llm.interrupt` | A tool asks a person (or for approval) | `interrupt`, `tool`, `question`, `context`, `to`, `type` (`input`, `approval`) |
| `llm.interrupt.answered` | The question is answered | `interrupt`, `answer`, `by`, `via` (`web` when answered in the page) |
| `llm.handoff` | The conversation goes to another agent | `to`, `note` |
| `llm.response` | The answer is sent | `recipients`, `text`, `structured` |
| `llm.conversation` | A conversation starts, ends, fails, is reopened or reset | `state`, `detail` |

Every event has the `conversation` it belongs to. Long texts are cut to 4000 characters.

## Link to the traces

With OpenTelemetry (see [observability](observability.md)), each message that the agent answers is a distributed
trace, and its events carry its `trace_id`. The page shows the traces of each conversation. Set where to open them,
with `{trace_id}` in its place, and they become links to Jaeger, Tempo, Langfuse, Phoenix...:

```bash
export SPADE_TRACE_URL="http://localhost:16686/trace/{trace_id}"   # Jaeger
```

or `agent.web.start(trace_url="http://localhost:16686/trace/{trace_id}")`. SPADE itself can trace the messages between
agents too (`spade.otel.instrument()`, with SPADE 4.3 or later), so a request that goes through SPADE, BDI and LLM agents
is a single trace.

```python
with agent.events.subscribe(kinds=["llm.model.response"]) as subscription:
    async for event in subscription:
        print(event.data["model"], event.data["input_tokens"], event.data["output_tokens"])
```

## JSON API

The page uses this API, which scripts can use too:

| Method | Path | What it does |
|---|---|---|
| `GET` | `/spade/api/llm` | The LLM behaviours: model, tools, guardrails, hooks, settings, usage, conversations and pending questions |
| `GET` | `/spade/api/llm/conversations/{id}` | A conversation: its state, usage, context (history) and pending question |
| `POST` | `/spade/api/llm/interrupts/{id}` | Answer a pending question: `{"answer": "..."}` |
| `POST` | `/spade/api/llm/conversations/{id}/reset` | Let an ended conversation go on |

The `POST` requests need a JSON body and come from pages of the same site.

From code, `LLMBehaviour.answer_interrupt(interrupt_id, answer)` answers a question on
behalf of the person who was asked, as the page does.

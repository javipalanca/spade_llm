# Coordinator Agent

A `CoordinatorAgent` is an `LLMAgent` whose LLM splits a task among a team of
subagents: it sends them the parts, one after another or at the same time, and
combines their answers into the answer for the user.

```python
from spade_llm import ChatAgent, CoordinatorAgent, LLMAgent

researcher = LLMAgent("researcher@localhost", "pwd", provider=provider,
                      system_prompt="Give the key facts about the topic you are asked.")
writer = LLMAgent("writer@localhost", "pwd", provider=provider,
                  system_prompt="Write a short note with the facts you are given.")
coordinator = CoordinatorAgent(
    "coordinator@localhost", "pwd", provider=provider,
    subagent_ids=["researcher@localhost", "writer@localhost"],
)
```

See [12_coordinator.py](https://github.com/javipalanca/spade_llm/blob/main/examples/12_coordinator.py)
for a complete program.

## How it works

```mermaid
sequenceDiagram
    participant U as User
    participant C as Coordinator (LLM)
    participant R as researcher
    participant W as writer
    U->>C: Write a note about XMPP
    C->>R: send_to_agent: key facts about XMPP
    R-->>C: open standard, federated, presence...
    C->>W: send_to_agent: write a note with these facts...
    W-->>C: Team, our agents talk over XMPP...
    C->>U: Here is the note: ...
```

The LLM of the coordinator has these tools:

| Tool | What it does |
|---|---|
| `send_to_agent(agent_id, message)` | Sends a task to one subagent and waits for its answer. For sequential work: the result is needed before going on. |
| `send_to_agents_parallel(tasks)` | Sends tasks (`[{"agent_id", "message"}, ...]`) to several subagents at once and waits for all the answers, in the order of the tasks. |
| `list_subagents()` | The subagents, what they do (from their [cards](multi-agent.md#directory-and-discovery), if they have one) and their status: `idle`, `working` or `timeout`. |
| `complete_task()` | Optional: the coordination is finished. The answer of the coordinator goes to the user anyway. |

The answer of the coordinator goes to whoever sent the task (or where
`routing_function` says).

### One coordination per conversation

Each conversation of the coordinator is a coordination of its own:

- The tasks of a conversation for the same subagent share a thread
  (`<conversation>:<subagent>`), so the subagent keeps the context of what it was
  asked in that conversation, and nothing of the other conversations.
- Several users can be served at the same time (`concurrent_conversations`), and
  the tasks sent in parallel run at the same time (`parallel_tool_calls`).
- The answers of the subagents are received without polling (see
  [Agent as a tool](multi-agent.md#how-the-answers-are-received)). An answer that
  does not arrive in `subagent_response_timeout` seconds (120 by default) is an
  error for the LLM, which decides what to do.

The subagents only see the messages the coordinator sends them, so the prompt of
the coordinator asks its LLM to include in each task all the information the
subagent needs.

### Subagents

A subagent can be any agent that answers in the thread of the message: an
`LLMAgent`, a `RetrievalAgent`, another `CoordinatorAgent` (a hierarchy of
teams), or a SPADE agent that answers with `msg.make_reply()`:

```python
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

class Calculator(Agent):
    class Answer(CyclicBehaviour):
        async def run(self):
            msg = await self.receive(timeout=10)
            if msg:
                reply = msg.make_reply()
                reply.body = str(eval_expression(msg.body))
                await self.send(reply)

    async def setup(self):
        self.add_behaviour(self.Answer())
```

With `discover_subagents=True` the agents of the
[directory of agents](multi-agent.md#directory-and-discovery) are subagents too,
and `subagent_ids` can be empty:

```python
coordinator = CoordinatorAgent("coordinator@localhost", "pwd", provider=provider, discover_subagents=True)
```

## Parameters

Besides those of `LLMAgent`:

| Parameter | Default | Description |
|---|---|---|
| `subagent_ids` | — | The JIDs of the subagents (required unless `discover_subagents=True`). |
| `subagent_response_timeout` | `120.0` | Seconds to wait for the answer of a subagent (`None` waits forever). |
| `discover_subagents` | `False` | The agents of the directory are subagents too. |
| `routing_function` | `None` | Where the answers of the coordinator go (by default, to whoever sent the task). |
| `system_prompt` | A prompt for coordination | It lists the subagents and explains when to work sequentially or in parallel. |

From code, `await coordinator.delegate(agent_id, message, conversation_id=None)`
sends a task to a subagent and returns its answer (`None` if it did not arrive
in time), and `await coordinator.subagents()` returns the subagents with their cards.

## Upgrading from the previous coordinator

The previous coordinator put the messages of all its subagents in one shared
conversation (`coordination_session`) and read their answers from its mailbox
while its LLM was working, so it could only process one message at a time.

- `coordination_session` is ignored (with a `DeprecationWarning`): each
  conversation is a coordination of its own.
- `CoordinationContextManager` is deprecated: the coordinator uses a plain
  `ContextManager`.
- `complete_task` is optional: the answer goes to the user without it, so a
  prompt that asks for it still works.
- The coordinator no longer forces `concurrent_conversations=False` and
  `parallel_tool_calls=False`.

## See also

- [Multi-agent patterns](multi-agent.md): agents as tools, handoffs, swarms, directory
- [Multi-agent API](../reference/api/multiagent.md)

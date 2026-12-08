# Workflows

An LLM agent decides by itself which tools and agents to use. When the order of the
work is known in advance (research, then write, then review until it is good, then
ask a person), it is simpler, cheaper and more predictable to write that order down:
a **workflow**.

```python
from spade_llm import AgentStep, HumanStep, Loop, Sequential, Workflow, WorkflowAgent

workflow = Workflow(
    AgentStep("researcher@localhost", prompt="Three key facts about: {input}", name="notes"),
    Loop(
        Sequential(
            AgentStep("writer@localhost", prompt="Write a post with {notes}. Last review: {output}", name="draft"),
            AgentStep("critic@localhost", prompt="Review this post: {draft}", name="review"),
        ),
        until=lambda ctx: "APPROVED" in ctx.state["review"],
        max_iterations=3,
    ),
    HumanStep("Publish this post?\n\n{draft}", kind="approval", name="approved"),
    name="blog",
)

blog = WorkflowAgent("blog@localhost", "secret", workflow)
await blog.start()
```

The order of the steps does not depend on an LLM, and the agents of the steps are
ordinary SPADE agents, asked by XMPP: they can be in other processes or machines.
Workflows run on asyncio, not on the FSM of SPADE: the FSM runs one state at a time,
without parallel steps or saved progress.

## The state

All the steps of a run share a dict, `ctx.state`:

| Key | Value |
|---|---|
| `input` | The input of the run (the body of the message, in a `WorkflowAgent`) |
| `output` | The output of the last step (the input before the first step) |
| `<name of a step>` | The output of that step (change it with `output_key=`) |
| `<loop>_iterations` | The iterations a `Loop` did |

The functions of the user (steps, conditions, prompts) get a **context** `ctx`:
`ctx.state`, `ctx.input`, `ctx.output`, `ctx.run_id`, `ctx.ask_agent()`,
`ctx.interrupt()` and `ctx.approve()`.

With a store, the state is saved as JSON: keep it to JSON values (texts, numbers,
lists, dicts).

## Steps

| Step | What it does | Output |
|---|---|---|
| `FunctionStep(fn)` (or just `fn`) | Runs a Python function (sync or async) with the context | What it returns (`None` keeps the previous output) |
| `AgentStep(jid, prompt=...)` | Asks an agent by XMPP | Its answer |
| `HumanStep(question, kind=...)` | Asks a person and pauses until the answer | The answer (`True`/`False` with `kind="approval"`) |
| `Sequential(*steps)` | Steps one after another | The output of the last one |
| `Parallel(*steps)` | Steps at the same time | A dict: name of each step → its output |
| `Loop(body, until=..., max_iterations=...)` | Repeats a step until a condition holds | The output of the last iteration |
| `Route(condition, {key: step}, default=...)` | Runs the branch of the key that the condition returns | The output of the branch |

Steps nest freely: a `Loop` of a `Sequential`, a `Parallel` inside a `Route`... A
workflow inside another one is its `root` step: `Workflow(step_a, other.root)`.

### Functions

```python
def word_count(ctx):
    ctx.state["words"] = len(ctx.state["draft"].split())   # returns None: the output does not change

async def check(ctx):
    answer = await ctx.ask_agent("checker@localhost", f"Check: {ctx.output}")
    return answer.startswith("OK")

Workflow(..., word_count, FunctionStep(check, name="checked"))
```

A function without parameters is called without the context.

### Agents

`AgentStep` sends a message and waits for the answer (without polling):

- **The message** is `prompt`, a template filled with the state (`"Review: {draft}"`;
  unknown keys stay as they are), or a function of the context. Without `prompt`, it is
  the output of the previous step.
- **The context of the agent**: the questions of a run to the same agent share a thread,
  so the agent remembers them (e.g. the writer in a loop of drafts and reviews).
  `keep_context=False` asks in a new thread each time.
- **No answer** in `timeout` seconds (120 by default) makes the step fail.

Any SPADE agent that answers in the thread of the message can be a step: an
`LLMAgent`, a `CoordinatorAgent`, another `WorkflowAgent`, a proxy of an A2A agent...

### People

`HumanStep` (or `ctx.interrupt()` / `ctx.approve()` in a function) asks a question
and **pauses the run**:

```python
async def confirm_order(ctx):
    if ctx.state["total"] > 1000:
        if not await ctx.approve(f"Approve an order of {ctx.state['total']} €?", to="manager@localhost"):
            return "rejected"
    return "confirmed"
```

The run is saved and nothing waits in memory. When the answer arrives, the step runs
again from its start and this time `interrupt()` returns the answer, so the code of a
step before its question must be safe to run twice (the steps already done are not
run again).

In a `WorkflowAgent` the question is sent by XMPP like the interrupts of an `LLMAgent`
(`message_type="interrupt"`): a `ChatAgent` (the next message of the user answers it)
or the [human expert web interface](human-in-the-loop.md) answer it. It goes to `to`,
or to the `interrupt_to` of the agent, or to whoever sent the message of the run; only
that one can answer.

### Loops and routes

```python
Loop(body, until=lambda ctx: "APPROVED" in ctx.output, max_iterations=3)

Route(
    lambda ctx: "refund" if "refund" in ctx.input.lower() else "other",
    {"refund": AgentStep("billing@localhost"), "other": AgentStep("support@localhost")},
    default=None,   # without a branch for the key: nothing is done
)
```

`until` and `condition` can be async. Their results are saved, so a resumed run
follows the same path. Use texts, numbers or booleans as the keys of a route.

## Running a workflow

### As an agent

`WorkflowAgent(jid, password, workflow)` runs the workflow for each message it gets
(`message_type="llm"`, as an `LLMAgent` or a `ChatAgent` send), with the body as
input, and answers with the output in the thread of the message (or with
`Error: the workflow ... failed: ...`). Several runs execute at the same time. With
`description`, `skills` and `directory=True` it publishes its card in the
[directory of agents](multi-agent.md#the-directory-of-agents).

```python
user = ChatAgent("user@localhost", "secret", target_agent_jid="blog@localhost")
question = await user.ask("SPADE agents")   # the question of the HumanStep
answer = await user.ask("yes")              # the output of the workflow
```

### From code

```python
result = await workflow.run("SPADE agents", requester=assistant.ask_agent)
if result.interrupted:
    print(result.question.question)
    result = await workflow.resume(result.run_id, answer="yes", requester=assistant.ask_agent)
print(result.status, result.output, result.state)
```

`requester` is how the `AgentStep`s ask agents: `ask_agent` of a running `LLMAgent`
or `WorkflowAgent`, or any `async (to, body, timeout, thread) -> answer`. A
`WorkflowResult` is `completed`, `interrupted` (with its `question`) or `failed` (with
its `error`).

## Checkpoints, errors and restarts

After each step the run is saved: its state, the steps done with their outputs, the
choices of routes and loops, and the answers to its questions. `resume(run_id)` goes
on from there without running again what is done:

- **Questions**: `resume(run_id, answer=...)` (a `WorkflowAgent` does it when the answer arrives).
- **Errors**: a failed step (an exception, an agent that did not answer) fails the run;
  `resume(run_id)` tries again from that step. In a `Parallel`, the other steps finish
  first, so they are not repeated.
- **Restarts**: with a `store`, the runs are in a `ConversationStore` (memory, SQLite
  or Redis, see [Persistence](persistence.md)) as `workflow:<name>:<run>`. When a
  `WorkflowAgent` starts, the runs that wait for an answer wait again, and the ones
  that were executing are resumed.

```python
from spade_llm.persistence import SQLiteConversationStore

workflow = Workflow(..., name="blog", store=SQLiteConversationStore("workflows.db"))
await workflow.list_runs("interrupted")   # checkpoints of the runs waiting for an answer
await workflow.forget(run_id)
```

`on_event` gets the events of the runs (`step_started`, `step_finished`,
`interrupted`, `completed`, `failed`), e.g. to log them or show the progress.

## Workflows or LLM agents?

| Use a workflow when... | Use an LLM agent (tools, coordinator, handoffs) when... |
|---|---|
| The steps and their order are known | The steps depend on the request |
| It must be predictable and auditable | It must adapt to unexpected cases |
| Some steps are plain code | The work is mostly language |

They mix well: an `AgentStep` can ask an LLM agent with tools, and an LLM agent can
use a `WorkflowAgent` as a tool (`AgentTool("blog@localhost")`).

## Example

[17_workflow.py](https://github.com/javipalanca/spade_llm/blob/main/examples/17_workflow.py):
research, a loop of writing and review, a function, two translations in parallel, the
approval of a person through a `ChatAgent`, a route, and a restart of the workflow
agent while it waits for the approval.

See also the [Workflows API](../reference/api/workflows.md).

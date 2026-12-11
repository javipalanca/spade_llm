# Multi-Agent Patterns

SPADE-LLM agents are SPADE agents: they talk through XMPP, so they can be in
the same process, in different processes or on different machines. This guide
shows the ways LLM agents work together, from a fixed pipeline to agents that
find each other at run time.

| Pattern | Who decides what happens next | Use it when | Example |
|---|---|---|---|
| [Pipeline](#pipeline) | Fixed in the code (`reply_to`, routing) | The steps are always the same | [08_multi_agent.py](https://github.com/javipalanca/spade_llm/blob/main/examples/08_multi_agent.py) |
| [Agent as a tool](#agent-as-a-tool) | The LLM of the agent that asks | An agent needs the help of others and goes on with their answers | [11_agent_as_tool.py](https://github.com/javipalanca/spade_llm/blob/main/examples/11_agent_as_tool.py) |
| [Coordinator](#coordinator) | The LLM of a coordinator | A task is split among a team of subagents | [12_coordinator.py](https://github.com/javipalanca/spade_llm/blob/main/examples/12_coordinator.py) |
| [Handoff and swarm](#handoff-and-swarm) | The LLM of the agent that has the conversation | The user should talk with the agent that knows best | [13_handoff_swarm.py](https://github.com/javipalanca/spade_llm/blob/main/examples/13_handoff_swarm.py) |
| [Directory and discovery](#directory-and-discovery) | The LLM, with the agents available now | The agents are not known in advance | [14_directory.py](https://github.com/javipalanca/spade_llm/blob/main/examples/14_directory.py) |

The patterns can be combined: a coordinator can discover its subagents, an
agent used as a tool can hand off a conversation, and so on.

## Starting the agents together

An agent that starts first may send a message to one that does not exist yet,
and the message is lost. With SPADE 4.3 or later, start them together, at a
barrier: none of them begins (no behaviour runs, no LLM is called) until all of
them have started, and the messages that arrive meanwhile wait in their mailboxes.

```python
await spade.start_agents([translator, summarizer, user], barrier=True)
```

The agents of several processes or machines meet with
`agent.start(barrier=spade.Barrier(name, jids))`, with the same name and JIDs in
each process. See
[Starting agents together](https://spadeagents.eu/docs/spade/develop/guides/barrier/)
in the SPADE documentation. The examples start their agents with
`start_together()` (in `examples/example_utils.py`), which uses a barrier when
SPADE has them.

## Pipeline

Each agent sends its answer to the next one with `reply_to` (or a
[routing function](routing.md)), and the last one answers the user:

```python
translator = LLMAgent("translator@localhost", "pwd", provider=provider, reply_to="summarizer@localhost")
summarizer = LLMAgent("summarizer@localhost", "pwd", provider=provider, reply_to="user@localhost")
```

The path of the messages is fixed: the LLMs do not choose it.

## Agent as a tool

`AgentTool` turns another agent into a tool. The LLM decides when to ask it,
gets its answer as the result of the tool and goes on:

```python
from spade_llm import AgentTool, LLMAgent

assistant = LLMAgent(
    "assistant@localhost", "pwd", provider=provider,
    system_prompt="Ask the translator for the English version and the critic for a review.",
    tools=[
        AgentTool("translator@localhost", description="Translates texts to English"),
        AgentTool("critic@localhost", description="Reviews texts"),
    ],
)
```

- The tool is called `ask_<name of the agent>` (`ask_translator`), with a
  `message` parameter. `name=` and `description=` change them.
- The other agent can be any agent that answers in the thread of the message:
  an `LLMAgent` does, and so does a SPADE agent that answers with `msg.make_reply()`.
- With parallel tool calls (the default), several agents are asked at the same time.
- The questions of one conversation to the same agent share a thread
  (`<conversation>:<agent>`), so that agent remembers what it was asked before.
  `keep_context=False` makes each call a new conversation.
- If the answer does not arrive in `timeout` seconds (120 by default), the LLM
  gets an error as the result and decides what to do.

An agent can also ask another one from code:

```python
answer = await assistant.ask_agent("translator@localhost", "Hola, mundo", timeout=30)
```

### How the answers are received

The request is a message with `performative=request` in its own thread, and the
agent that asks waits for a message of the agent asked in that thread. The
answers are received by a behaviour of their own (`ReplyReceiver`), so the wait
does not poll the mailbox and does not block other conversations. An answer that
arrives after the timeout is recognised and dropped (it is not taken as a new
message, which could start an endless exchange between two agents).

## Coordinator

A `CoordinatorAgent` is an `LLMAgent` with tools to delegate to its subagents
and combine their answers. See the [Coordinator Agent guide](coordinator-agent.md).

```python
from spade_llm import CoordinatorAgent

coordinator = CoordinatorAgent(
    "coordinator@localhost", "pwd", provider=provider,
    subagent_ids=["researcher@localhost", "writer@localhost"],
)
```

## Handoff and swarm

With a handoff, an agent transfers the conversation to another agent, which
goes on with it and answers the user. A `HandoffTool` gives the LLM that choice:

```python
from spade_llm import HandoffTool, LLMAgent

triage = LLMAgent(
    "triage@localhost", "pwd", provider=provider,
    system_prompt="Transfer the questions about invoices to the billing agent.",
    tools=[HandoffTool("billing@localhost", description="invoices, payments and refunds")],
)
```

The tool is called `transfer_to_<name of the agent>`, with an optional `note`
for the next agent. When the LLM calls it:

1. The first agent sends the conversation to the other one: the last message of
   the user, the history (the texts of the user and the assistant, without tool
   calls) and the note. Its conversation ends with the state `handed_off`
   (`on_conversation_end` gets that reason).
2. The other agent answers the user, in the same conversation (`thread`). Its
   answers carry the `handoff_from` metadata.
3. A `ChatAgent` follows the handoff: its next messages go to the new agent.
   Other senders can keep writing to the first agent, which forwards the messages.

A tool can also transfer the conversation by raising `Handoff`:

```python
from spade_llm import Handoff, tool

@tool
def escalate(reason: str) -> str:
    """Escalate the conversation to a human operator."""
    raise Handoff("operator@localhost", note=reason)
```

### Swarm

Agents that can transfer the conversation to each other form a swarm: there is
no central coordinator, and the conversation goes to whoever knows best.

```python
triage = LLMAgent("triage@localhost", ..., tools=[HandoffTool("billing@localhost"), HandoffTool("support@localhost")])
billing = LLMAgent("billing@localhost", ..., tools=[HandoffTool("support@localhost"), HandoffTool("triage@localhost")])
support = LLMAgent("support@localhost", ..., tools=[HandoffTool("billing@localhost"), HandoffTool("triage@localhost")])
```

A conversation handed back to an agent that had it before goes on there, with
the history of the whole conversation.

!!! note "Agent as a tool or handoff?"
    With an `AgentTool` the first agent keeps the conversation: it gets the answer
    of the other agent and writes the answer for the user. With a handoff the
    other agent takes the conversation and talks with the user directly.

## Directory and discovery

Agents can publish a card that says what they do, and find the cards of the
others. The cards are kept in the PubSub service of the XMPP server
([XEP-0060](https://xmpp.org/extensions/xep-0060.html), through
[spade_pubsub](https://github.com/javipalanca/spade_pubsub)): each agent has a
node, `spade_llm.agents.<jid>`, with its card.

```python
weather = LLMAgent(
    "weather@localhost", "pwd", provider=provider, tools=[forecast],
    description="Weather forecasts for any city",
    skills=["weather", "forecast"],
    directory=True,   # publish the card when it starts, remove it when it stops
)
```

The card (`AgentCard`) has the JID, a name, the description, the skills, the
tools of the agent (name and description) and free `metadata`.
`agent.card()` builds it and `agent.publish_card()` publishes it again (for
example, after adding tools).

From code, any `LLMAgent` can search the directory:

```python
cards = await assistant.find_agents()                     # all of them
cards = await assistant.find_agents("weather forecast")   # cards with all these words
cards = await assistant.find_agents(skill="translation")  # agents with a skill
for card in cards:
    print(card.summary())
```

And its LLM can do the same with the discovery tools:

```python
from spade_llm import LLMAgent, discovery_tools

assistant = LLMAgent(
    "assistant@localhost", "pwd", provider=provider,
    system_prompt="Find in the directory the agents that can answer the user, and ask them.",
    tools=discovery_tools(),   # find_agents(query, skill) and ask_agent(agent, message)
)
```

`ask_agent` only asks the agents of the directory, so the LLM cannot write to
any address (`discovery_tools(only_directory=False)` allows it).

The directory works with any XMPP server with PubSub: the embedded server of
SPADE (`spade run`), Prosody, ejabberd, Openfire... The service is
`pubsub.<domain of the agent>`; for another one, set the directory of the
agent before starting it:

```python
from spade_llm import AgentDirectory

weather = LLMAgent("weather@example.org", "pwd", provider=provider, directory=True)
weather.directory = AgentDirectory(weather, service="pubsub.example.org")
await weather.start()
```

If the server has no PubSub service the card is not published (a warning is
logged) and the agent works as usual.

!!! tip "Cards are cached"
    The directory reads the list of agents at most every 5 seconds
    (`AgentDirectory(cache_seconds=...)`). A card that changes is updated at once:
    the agents that read it are subscribed to its node.

## See also

- [Coordinator Agent](coordinator-agent.md)
- [Routing](routing.md): pipelines and conditional routing
- [Conversations](conversations.md): conversation states, including `handed_off`
- [Multi-agent API](../reference/api/multiagent.md)

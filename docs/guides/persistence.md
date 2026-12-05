# Persistence

By default an agent keeps its conversations in memory: they are lost when it stops.
With a **conversation store** each conversation is saved after every message, and a
new agent with the same store continues the conversations where they were: the
history, the state of hooks and tools (`ctx.state`), the limits, the token usage and
the [interrupts](human-in-the-loop.md#interrupts) waiting for an answer.

```python
from spade_llm import LLMAgent, SQLiteConversationStore

agent = LLMAgent(
    "assistant@localhost", "password",
    provider=provider,
    conversation_store=SQLiteConversationStore("conversations.db"),
)
```

## Stores

| Store | Use |
|---|---|
| `InMemoryConversationStore()` | Tests; several agents in one process |
| `SQLiteConversationStore(path)` | One machine; nothing to install |
| `RedisConversationStore(url)` | Several machines; `pip install spade_llm[redis]`. `ttl=` expires old conversations |

Each agent saves its conversations in its own **namespace** (by default its bare JID),
so several agents can share a database. `store.list_conversations()`, `store.load(id)`
and `store.delete(id)` give access to the saved conversations.

A conversation is loaded from the store when one of its messages arrives and it is not
in memory. With `max_conversations=N` only the N most recently used conversations are
kept in memory; the others are reloaded when needed (without a store they are
forgotten). Conversations being processed or waiting for an interrupt are kept.

```python
agent = LLMAgent(
    "assistant@localhost", "password",
    provider=provider,
    conversation_store=RedisConversationStore("redis://localhost:6379/0", ttl=7 * 24 * 3600),
    max_conversations=1000,
)
```

`agent.forget_conversation(id)` removes a conversation from memory (it stays in the store).

## Your own store

Subclass `ConversationStore` and implement `load`, `save`, `delete`,
`list_conversations`, `save_interrupt`, `delete_interrupt` and `load_interrupts`
(see the [API reference](../reference/api/persistence.md)). The data are JSON-compatible
dicts.

See [`examples/04_persistence.py`](https://github.com/javipalanca/spade_llm/blob/main/examples/04_persistence.py).

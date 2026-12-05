# Streaming

With `stream=True` the agent sends the text of the answer **while the LLM writes it**,
so users do not wait for the whole answer:

```python
agent = LLMAgent(
    "assistant@localhost", "password",
    provider=LLMProvider(model="openai/gpt-4o-mini"),
    stream=True,
    stream_interval=0.2,   # seconds of text in each stream message
)
```

`ChatAgent` prints the text as it arrives. To show it elsewhere (a web page, a GUI),
use `on_stream_chunk`:

```python
chat = ChatAgent(
    "user@localhost", "password",
    target_agent_jid="assistant@localhost",
    on_stream_chunk=lambda text, sender: print(text, end="", flush=True),
    display_callback=lambda answer, sender: print(),
)
```

## The messages

The receiver of the answer (`reply_to`, or the sender) gets:

1. Stream messages, with metadata `message_type="llm_stream"`, `stream_id` and `seq`
   (0, 1, 2...), in the thread of the conversation. Each has the text generated during
   `stream_interval` seconds (0 sends each piece in its own message).
2. The complete answer as usual (`message_type="llm"`), with the same `stream_id`: it
   closes the stream and is the authoritative text (hooks may have changed it).

Agents that do not know about streaming just see the final answer, since templates
for `message_type="llm"` do not match the stream messages.

## When the answer is not streamed

- With structured output (`output_schema`): the JSON is only useful complete.
- With output guardrails: the text must be checked before anyone sees it.
- With a routing function: the receiver depends on the complete answer.
- Tool calls are not streamed; the text of the final answer is.

Custom providers stream by setting `supports_streaming = True` and implementing
`stream_llm_response(..., on_text)`; the others give the whole text at once.

See [`examples/07_streaming.py`](https://github.com/javipalanca/spade_llm/blob/main/examples/07_streaming.py).

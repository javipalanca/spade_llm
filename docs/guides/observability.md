# Observability

!!! tip "See it live"
    The [LLM inspector](web-inspector.md) of the web interface shows the LLM calls,
    tool calls, tokens and cost of each conversation while the agent runs.

## Tokens and cost

Each agent counts the LLM calls, tokens and cost (in USD, from LiteLLM's price list)
of every conversation:

```python
usage = agent.get_usage("conversation-id")   # one conversation
total = agent.get_usage()                    # all of them
print(usage.llm_calls, usage.input_tokens, usage.output_tokens, usage.total_tokens, usage.cost)
```

`cost` is `None` when the model has no known price (e.g. local models). Usage is saved
with the conversation by a [conversation store](persistence.md). A [hook](hooks.md) can
use it, e.g. to stop a conversation that exceeds a budget.

## OpenTelemetry traces

With OpenTelemetry installed, the agents create spans that follow the
[GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/):

| Span | Kind | Main attributes |
|---|---|---|
| `invoke_agent` | SERVER | `gen_ai.agent.name`, `gen_ai.conversation.id` |
| `chat {model}` | CLIENT | `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons` |
| `execute_tool {name}` | INTERNAL | `gen_ai.tool.name`, `gen_ai.tool.call.id`; errors set `error.type` |
| `retrieval` | SERVER | in `RetrievalAgent` |

```bash
pip install "spade_llm[otel]" opentelemetry-sdk opentelemetry-exporter-otlp
```

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider = TracerProvider(resource=Resource.create({"service.name": "my-agents"}))
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)
```

Any OTLP backend works: Jaeger, Grafana Tempo, Langfuse, Arize Phoenix, Honeycomb...
Without OpenTelemetry installed, tracing costs nothing.

### Distributed traces

The trace context travels in the metadata of the XMPP messages (`traceparent` and
`tracestate`, W3C Trace Context). When an agent answers a message, its `invoke_agent`
span is a child of the span of the agent that sent it, so the work of several agents
is **one trace**, even when they run on different machines. `ChatAgent`,
`CoordinatorAgent`, `RetrievalTool` and the human interaction tools propagate it too.

```
trace e6d8c2ce6d5269d001df352ddf2b450b
   invoke_agent researcher@localhost
      chat gpt-4o-mini            812+35 tokens
      execute_tool search_papers
      chat gpt-4o-mini            901+20 tokens
      invoke_agent writer@localhost
         chat gpt-4o-mini         310+48 tokens
```

See [`examples/09_observability.py`](https://github.com/javipalanca/spade_llm/blob/main/examples/09_observability.py).

LiteLLM's own callbacks (Langfuse, Helicone...) also work: the provider sends the
conversation id as `session_id` in the LiteLLM metadata.

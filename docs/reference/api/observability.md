# Observability API

See the [Observability guide](../../guides/observability.md) and the
[LLM inspector](../../guides/web-inspector.md).

::: spade_llm.usage.Usage

::: spade_llm.tracing
    options:
      members:
        - start_span
        - inject_trace_context
        - extract_trace_context

## Events of the LLM inspector

::: spade_llm.events
    options:
      members:
        - preview
        - tool_calls_info
        - MAX_TEXT

::: spade_llm.web
    options:
      members:
        - LLMWebExtension
        - install
        - llm_behaviours

"""OpenTelemetry tracing with the GenAI semantic conventions.

When ``opentelemetry-api`` is installed (``pip install spade_llm[otel]``) the
agents create spans for each message (``invoke_agent``), each LLM call
(``chat``) and each tool call (``execute_tool``). Without an OpenTelemetry SDK
configured these spans cost almost nothing; configure one (exporter, tracer
provider) to send them to Jaeger, Langfuse, Phoenix, Grafana...

The trace context travels in the metadata of the XMPP messages (W3C
``traceparent``/``tracestate``), so a request handled by several agents, even
on different machines, shows up as one distributed trace.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from .version import __version__

logger = logging.getLogger("spade_llm.tracing")

try:
    from opentelemetry import propagate, trace
    from opentelemetry.trace import SpanKind, Status, StatusCode

    HAS_OTEL = True
except ImportError:  # pragma: no cover - exercised only without opentelemetry
    HAS_OTEL = False

#: Metadata keys of the XMPP messages that carry the trace context
TRACE_METADATA_KEYS = ("traceparent", "tracestate")

_KINDS = {}
if HAS_OTEL:
    _KINDS = {
        "internal": SpanKind.INTERNAL,
        "server": SpanKind.SERVER,
        "client": SpanKind.CLIENT,
        "producer": SpanKind.PRODUCER,
        "consumer": SpanKind.CONSUMER,
    }


def _clean(attributes: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Drop ``None`` values and turn unsupported values into strings."""
    cleaned = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = [v if isinstance(v, (str, bool, int, float)) else str(v) for v in value]
        elif not isinstance(value, (str, bool, int, float)):
            value = str(value)
        cleaned[key] = value
    return cleaned


@contextmanager
def start_span(
    name: str,
    kind: str = "internal",
    attributes: Optional[Dict[str, Any]] = None,
    parent: Optional[Any] = None,
) -> Iterator[Optional[Any]]:
    """
    Start a span as the current one (a no-op without OpenTelemetry).

    Args:
        name: Span name.
        kind: ``internal``, ``server``, ``client``, ``producer`` or ``consumer``.
        attributes: Span attributes (``None`` values are skipped).
        parent: Parent context (e.g. from :func:`extract_trace_context`); by default the current one.
    """
    if not HAS_OTEL:
        yield None
        return
    tracer = trace.get_tracer("spade_llm", __version__)
    with tracer.start_as_current_span(
        name,
        context=parent,
        kind=_KINDS.get(kind, SpanKind.INTERNAL),
        attributes=_clean(attributes),
    ) as span:
        yield span


def set_attributes(span: Optional[Any], attributes: Dict[str, Any]) -> None:
    """Set attributes on a span (ignores ``None`` spans and values)."""
    if span is not None and span.is_recording():
        span.set_attributes(_clean(attributes))


def set_error(span: Optional[Any], error: Any) -> None:
    """Mark a span as failed."""
    if span is None or not span.is_recording():
        return
    description = str(error)
    span.set_status(Status(StatusCode.ERROR, description))
    span.set_attribute("error.type", type(error).__name__ if isinstance(error, BaseException) else "tool_error")


def current_trace_id() -> Optional[str]:
    """The id of the current distributed trace (32 hex digits), or None if there is none."""
    if not HAS_OTEL:
        return None
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def inject_trace_context(message: Any) -> None:
    """Put the current trace context in the metadata of an outgoing message."""
    if not HAS_OTEL:
        return
    carrier: Dict[str, str] = {}
    try:
        propagate.inject(carrier)
    except Exception as e:  # never break messaging because of tracing
        logger.debug("Could not inject the trace context: %s", e)
        return
    for key, value in carrier.items():
        message.set_metadata(key, value)


def extract_trace_context(message: Any) -> Optional[Any]:
    """The trace context carried by an incoming message, if any."""
    if not HAS_OTEL:
        return None
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    carrier = {key: metadata[key] for key in TRACE_METADATA_KEYS if metadata.get(key)}
    if not carrier:
        return None
    try:
        return propagate.extract(carrier)
    except Exception as e:
        logger.debug("Could not extract the trace context: %s", e)
        return None


def provider_name(model: Optional[str]) -> Optional[str]:
    """The ``gen_ai.provider.name`` for a LiteLLM model name (``"openai/gpt-4o"`` -> ``"openai"``)."""
    if model and "/" in model:
        return model.split("/", 1)[0]
    return None

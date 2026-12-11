"""The events of the reasoning of an LLM agent (``llm.*``).

With SPADE 4.3 or later every agent has an event bus (``agent.events``), which its
web interface shows live. An :class:`~spade_llm.behaviour.LLMBehaviour` publishes
there what it does, so the LLM inspector of the web interface (and any other code
that reads ``agent.events``) can follow it:

=========================== =====================================================
Kind                        When
=========================== =====================================================
``llm.message``             A message to answer arrives.
``llm.guardrail``           A guardrail blocks, changes or warns about a text.
``llm.model.request``       The LLM is called.
``llm.model.response``      The LLM answers: text, tool calls, tokens and cost.
``llm.model.error``         The LLM call fails.
``llm.tool.call``           A tool is called, with its arguments.
``llm.tool.result``         A tool returns (or fails).
``llm.interrupt``           A tool asks someone a question (or for approval).
``llm.interrupt.answered``  The question is answered: the conversation resumes.
``llm.handoff``             The conversation is transferred to another agent.
``llm.response``            The answer is sent.
``llm.conversation``        A conversation changes its state (it ends, fails...).
=========================== =====================================================

Every event has the ``conversation`` it belongs to and, when it happens inside an
OpenTelemetry trace (see :mod:`spade_llm.tracing`), its ``trace_id``. The texts are cut to
:data:`MAX_TEXT` characters. With an older SPADE nothing is published.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

#: The longest text kept in an event (prompts, answers, tool results...)
MAX_TEXT = 4000

#: The function that publishes an event: ``publish(kind, **data)``
Publisher = Callable[..., None]


def preview(value: Any, limit: int = MAX_TEXT) -> Optional[str]:
    """A value as text for an event: JSON for structures, cut to ``limit`` characters."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        if hasattr(value, "model_dump"):  # a Pydantic model (structured output)
            value = value.model_dump()
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > limit:
        return text[:limit] + f"… ({len(text) - limit} more characters)"
    return text


def tool_calls_info(tool_calls: Any) -> list:
    """The tool calls of an LLM response, for an event."""
    calls = []
    for call in tool_calls or []:
        calls.append(
            {
                "id": call.get("id"),
                "name": call.get("name"),
                "arguments": preview(call.get("arguments") or {}, 1000),
            }
        )
    return calls


def no_publish(kind: str, /, **data: Any) -> None:
    """A publisher that does nothing (the agent has no event bus, or tracing is off)."""

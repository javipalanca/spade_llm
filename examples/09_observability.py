"""
09 · Observability: tokens, cost and distributed traces.

Each agent counts the tokens and cost of its LLM calls, per conversation. With
OpenTelemetry (``pip install spade_llm[otel] opentelemetry-sdk``) the agents
create spans following the GenAI conventions (``invoke_agent``, ``chat``,
``execute_tool``), and the trace context travels in the XMPP messages: the work
of several agents, even on different machines, is one trace.

Here the spans are printed; in production export them to Jaeger, Grafana Tempo,
Langfuse, Phoenix... with an OTLP exporter.

Run it::

    python examples/09_observability.py
"""

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import ChatAgent, LLMAgent, tool, tool_call

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError:
    trace = None


@tool
def search_papers(topic: str) -> list:
    """Search scientific papers about a topic."""
    return [f"A survey on {topic}", f"{topic} in practice"]


def print_trace(spans):
    """The spans as a tree, with the agent, tokens and the trace id."""
    children = {}
    for span in spans:
        parent = span.parent.span_id if span.parent else None
        children.setdefault(parent, []).append(span)
    known = {span.context.span_id for span in spans}
    roots = [s for s in spans if not s.parent or s.parent.span_id not in known]

    def show(span, depth):
        attributes = span.attributes or {}
        details = []
        if "gen_ai.agent.name" in attributes:
            details.append(attributes["gen_ai.agent.name"])
        if "gen_ai.usage.input_tokens" in attributes:
            details.append(
                f"{attributes['gen_ai.usage.input_tokens']}+{attributes['gen_ai.usage.output_tokens']} tokens"
            )
        duration = (span.end_time - span.start_time) / 1e6
        print(f"{'   ' * depth}{span.name:<28} {duration:7.1f} ms  {' · '.join(details)}")
        for child in sorted(children.get(span.context.span_id, []), key=lambda s: s.start_time):
            show(child, depth + 1)

    for root in sorted(roots, key=lambda s: s.start_time):
        print(f"trace {format(root.context.trace_id, '032x')}")
        show(root, 1)


async def main():
    exporter = None
    if trace is not None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
    else:
        print("(OpenTelemetry is not installed: only usage is shown)\n")

    researcher = LLMAgent(
        "researcher@localhost",
        "secret",
        provider=make_provider(
            [tool_call("search_papers", topic="multi-agent systems"), "Two papers: a survey and a practical guide."]
        ),
        tools=[search_papers],
        reply_to="writer@localhost",
        system_prompt="Find papers about the topic.",
    )
    writer = LLMAgent(
        "writer@localhost",
        "secret",
        provider=make_provider(["Start with the survey on multi-agent systems, then read the practical guide."]),
        reply_to="user@localhost",
        system_prompt="Write a reading recommendation.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="researcher@localhost", display_callback=quiet)
    for agent in (researcher, writer, user):
        await agent.start()

    print(f"answer: {await user.ask('What should I read about multi-agent systems?')}\n")

    for agent in (researcher, writer):
        usage = agent.get_usage()
        print(
            f"{agent.jid.user:<10} {usage.llm_calls} LLM calls, "
            f"{usage.input_tokens} input + {usage.output_tokens} output tokens, cost {usage.cost or 0:.6f} USD"
        )

    for agent in (user, writer, researcher):
        await agent.stop()

    if exporter is not None:
        print()
        print_trace(exporter.get_finished_spans())


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

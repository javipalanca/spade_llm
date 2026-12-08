"""
17 · Workflows: fixed steps with a shared state, saved after each step.

When the order of the work is known, it does not need to be decided by an LLM:
``Sequential``, ``Parallel``, ``Loop`` and ``Route`` combine agents (``AgentStep``,
asked by XMPP), Python functions and questions to people (``HumanStep``). The
outputs of the steps are kept in a shared state that the next steps use
(``"{notes}"`` in a prompt is the output of the step ``notes``).

A ``WorkflowAgent`` serves the workflow as one more agent: each message it gets is a
run and the output is the answer. The progress is saved after each step (here in
SQLite), so a run waits for a person without anything in memory and goes on after
a restart.

Run it::

    python examples/17_workflow.py
"""

import tempfile
from pathlib import Path

import spade
from example_utils import choose_llm, make_provider, quiet

from spade_llm import (
    AgentStep,
    ChatAgent,
    HumanStep,
    LLMAgent,
    Loop,
    Parallel,
    Route,
    Sequential,
    Workflow,
    WorkflowAgent,
)
from spade_llm.persistence import SQLiteConversationStore


def word_count(ctx):
    """A Python step: it reads the state and writes in it."""
    ctx.state["words"] = len(ctx.state["draft"].split())


def scripted_translation(messages, tools):
    if "Spanish" in messages[-1]["content"]:
        return "Los agentes de SPADE hablan por XMPP, un protocolo abierto, con mensajes asíncronos."
    return "Les agents SPADE communiquent via XMPP, un protocole ouvert, avec des messages asynchrones."


def blog_workflow(store):
    return Workflow(
        AgentStep("researcher@localhost", prompt="Three key facts about: {input}", name="notes"),
        # Write and review until the critic approves (at most 3 rounds)
        Loop(
            Sequential(
                AgentStep(
                    "writer@localhost",
                    prompt="Write a short post about {input} with these facts: {notes}. Last review: {output}",
                    name="draft",
                ),
                AgentStep("critic@localhost", prompt="Review this post: {draft}", name="review"),
            ),
            until=lambda ctx: "APPROVED" in ctx.state["review"],
            max_iterations=3,
        ),
        word_count,
        # Two translations at the same time
        Parallel(
            AgentStep("translator@localhost", prompt="Translate to Spanish: {draft}", name="spanish"),
            AgentStep("translator@localhost", prompt="Translate to French: {draft}", name="french", keep_context=False),
        ),
        HumanStep("Publish this post ({words} words)?\n\n{draft}", kind="approval", name="approved"),
        Route(
            lambda ctx: ctx.state["approved"],
            {
                True: lambda ctx: (
                    f"Published in 3 languages:\n- {ctx.state['draft']}\n- {ctx.state['spanish']}\n"
                    f"- {ctx.state['french']}"
                ),
                False: lambda: "Not published.",
            },
        ),
        name="blog",
        store=store,
    )


async def main():
    researcher = LLMAgent(
        "researcher@localhost",
        "secret",
        provider=make_provider(["XMPP is open; SPADE agents use it; messages are asynchronous."]),
        system_prompt="Give three short facts about the topic, in one line.",
    )
    writer = LLMAgent(
        "writer@localhost",
        "secret",
        provider=make_provider(
            [
                "SPADE agents talk through XMPP.",
                "SPADE agents talk through XMPP, an open protocol, with asynchronous messages.",
            ]
        ),
        system_prompt="You write very short blog posts (one or two sentences).",
    )
    critic = LLMAgent(
        "critic@localhost",
        "secret",
        provider=make_provider(["Too short: say that XMPP is open and asynchronous.", "APPROVED"]),
        system_prompt="Review the post. Answer APPROVED if it is good, or say what to improve.",
    )
    translator = LLMAgent(
        "translator@localhost",
        "secret",
        # The two translations are asked at the same time: the scripted answer depends on the language
        provider=make_provider(default=scripted_translation),
        system_prompt="Translate the text. Answer only with the translation.",
    )
    store = SQLiteConversationStore(str(Path(tempfile.mkdtemp()) / "workflows.db"))
    blog = WorkflowAgent("blog@localhost", "secret", blog_workflow(store))
    user = ChatAgent("user@localhost", "secret", target_agent_jid="blog@localhost", display_callback=quiet)
    for agent in (researcher, writer, critic, translator, blog, user):
        await agent.start()

    print("user > SPADE agents and XMPP")
    print(f"blog > {await user.ask('SPADE agents and XMPP', timeout=120)}")

    # The run waits for the approval: nothing is in memory, so the agent can restart
    await blog.stop()
    blog = WorkflowAgent("blog@localhost", "secret", blog_workflow(store))
    await blog.start()
    print("\n(the workflow agent restarted)\n")

    print("user > yes")
    print(f"blog > {await user.ask('yes', timeout=120)}")

    (run,) = await blog.workflow.list_runs()
    print(f"\nRun {run['run_id']}: {run['status']}, {run['state']['loop_iterations']} rounds of writing and review")

    for agent in (user, blog, translator, critic, writer, researcher):
        await agent.stop()
    await store.close()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

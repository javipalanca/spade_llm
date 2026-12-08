"""Workflows: steps, shared state, checkpoints, interrupts and resuming."""

import asyncio

import pytest

from spade_llm.persistence import InMemoryConversationStore
from spade_llm.workflows import (
    AgentStep,
    FunctionStep,
    HumanStep,
    Loop,
    Parallel,
    Route,
    Sequential,
    Workflow,
)
from spade_llm.workflows.steps import render


class Agents:
    """A fake requester: each agent answers with a function of the message (and its thread)."""

    def __init__(self, **answers):
        self.answers = answers
        self.calls = []

    async def __call__(self, to, body, timeout, thread):
        self.calls.append((to, body, thread))
        answer = self.answers[to.split("@")[0]]
        return answer(body, thread) if callable(answer) else answer


class TestSteps:
    @pytest.mark.asyncio
    async def test_functions_share_the_state(self):
        def double(ctx):
            return ctx.output * 2

        async def plus_one(ctx):
            return ctx.output + 1

        def remember(ctx):
            ctx.state["seen"] = ctx.output  # returns None: the output does not change

        result = await Workflow(double, plus_one, remember, FunctionStep(lambda: "no context", name="constant")).run(5)

        assert result.completed
        assert result.output == "no context"
        assert result.state["double"] == 10 and result.state["plus_one"] == 11 and result.state["seen"] == 11
        assert result.state["input"] == 5

    @pytest.mark.asyncio
    async def test_output_key(self):
        workflow = Workflow(
            FunctionStep(lambda ctx: "a", output_key="first"),
            FunctionStep(lambda ctx: "b", output_key=None),
            output_key="first",
        )

        result = await workflow.run()

        assert result.output == "a"
        assert "<lambda>" not in result.state and result.state["output"] == "b"

    @pytest.mark.asyncio
    async def test_agent_steps(self):
        agents = Agents(
            researcher=lambda body, thread: f"notes about {body}",
            writer=lambda body, thread: f"post: {body}",
        )
        workflow = Workflow(
            AgentStep("researcher@localhost", name="notes"),
            AgentStep("writer@localhost", prompt="Write about {input} with {notes} ({missing})", name="draft"),
        )

        result = await workflow.run("SPADE", run_id="r1", requester=agents)

        assert result.output == "post: Write about SPADE with notes about SPADE ({missing})"
        assert agents.calls[0] == ("researcher@localhost", "SPADE", "r1:researcher@localhost")
        assert agents.calls[1][2] == "r1:writer@localhost"

    @pytest.mark.asyncio
    async def test_agent_step_with_a_prompt_function_and_without_context(self):
        agents = Agents(writer=lambda body, thread: thread)
        step = AgentStep("writer@localhost", prompt=lambda ctx: f"[{ctx.input}]", keep_context=False)

        result = await Workflow(step).run("x", run_id="r1", requester=agents)

        assert agents.calls[0][1] == "[x]"
        assert result.output.startswith("r1:writer@localhost:")

    @pytest.mark.asyncio
    async def test_no_answer_fails_and_resume_retries_only_that_step(self):
        answers = iter([None, "late answer"])
        agents = Agents(writer=lambda body, thread: next(answers))
        counted = []
        workflow = Workflow(lambda ctx: counted.append(1) or "text", AgentStep("writer@localhost", timeout=3))

        failed = await workflow.run(requester=agents)
        resumed = await workflow.resume(failed.run_id, requester=agents)

        assert failed.failed and failed.error == "StepFailed: writer@localhost did not answer within 3 seconds"
        assert resumed.completed and resumed.output == "late answer"
        assert counted == [1]

    @pytest.mark.asyncio
    async def test_without_requester_agents_cannot_be_asked(self):
        result = await Workflow(AgentStep("writer@localhost")).run("x")

        assert result.failed and "cannot ask agents" in result.error

    def test_render(self):
        assert render("{a} {b} {{literal}}", {"a": 1}) == "1 {b} {literal}"
        assert render("no fields", {}) == "no fields"


class TestParallel:
    @pytest.mark.asyncio
    async def test_steps_run_at_the_same_time(self):
        started = asyncio.Event()

        async def first(ctx):
            await started.wait()
            return "one"

        async def second(ctx):
            started.set()
            return "two"

        result = await asyncio.wait_for(Workflow(Parallel(first, second, name="both", output_key="both")).run(), 2)

        assert result.output == {"first": "one", "second": "two"}
        assert result.state["both"] == result.output

    @pytest.mark.asyncio
    async def test_a_failure_waits_for_the_others_and_resume_repeats_only_it(self):
        calls = {"ok": 0, "flaky": 0}

        async def ok(ctx):
            await asyncio.sleep(0.01)
            calls["ok"] += 1
            return "ok"

        def flaky(ctx):
            calls["flaky"] += 1
            if calls["flaky"] == 1:
                raise RuntimeError("boom")
            return "fixed"

        workflow = Workflow(Parallel(ok, flaky))
        failed = await workflow.run()
        resumed = await workflow.resume(failed.run_id)

        assert failed.failed and failed.error == "RuntimeError: boom"
        assert resumed.output == {"ok": "ok", "flaky": "fixed"}
        assert calls == {"ok": 1, "flaky": 2}


class TestLoop:
    @pytest.mark.asyncio
    async def test_until(self):
        reviews = iter(["needs work", "needs work", "APPROVED", "never"])
        agents = Agents(
            writer=lambda body, thread: f"draft after: {body}",
            critic=lambda body, thread: next(reviews),
        )
        loop = Loop(
            Sequential(
                AgentStep("writer@localhost", name="draft"),
                AgentStep("critic@localhost", prompt="Review: {draft}", name="review"),
            ),
            until=lambda ctx: "APPROVED" in ctx.state["review"],
            max_iterations=5,
        )

        result = await Workflow(loop).run("first idea", requester=agents)

        assert result.output == "APPROVED"
        assert result.state["loop_iterations"] == 3
        assert [call[1] for call in agents.calls if call[0].startswith("writer")] == [
            "first idea",
            "needs work",
            "needs work",
        ]

    @pytest.mark.asyncio
    async def test_max_iterations(self):
        result = await Workflow(Loop(lambda ctx: ctx.output + 1, until=lambda ctx: False, max_iterations=4)).run(0)

        assert result.output == 4 and result.state["loop_iterations"] == 4

    @pytest.mark.asyncio
    async def test_async_until_and_no_until(self):
        async def until(ctx):
            return ctx.output >= 2

        assert (await Workflow(Loop(lambda ctx: ctx.output + 1, until=until)).run(0)).output == 2
        assert (await Workflow(Loop(lambda ctx: ctx.output + 1, max_iterations=3)).run(0)).output == 3

    def test_max_iterations_must_be_positive(self):
        with pytest.raises(ValueError):
            Loop(lambda ctx: None, max_iterations=0)


class TestRoute:
    @pytest.mark.asyncio
    async def test_branches_and_default(self):
        route = Route(
            lambda ctx: "refund" if "refund" in ctx.input else ctx.input,
            {"refund": lambda ctx: "billing", "hello": lambda ctx: "greeting"},
            default=lambda ctx: "support",
        )
        workflow = Workflow(route)

        assert (await workflow.run("I want a refund")).output == "billing"
        assert (await workflow.run("hello")).output == "greeting"
        assert (await workflow.run("other")).output == "support"

    @pytest.mark.asyncio
    async def test_without_a_branch_nothing_changes(self):
        result = await Workflow(Route(lambda ctx: "nothing", {"x": lambda ctx: "x"})).run("input")

        assert result.completed and result.output == "input"

    @pytest.mark.asyncio
    async def test_the_choice_is_kept_when_resumed(self):
        conditions = []

        def condition(ctx):
            conditions.append(1)
            return True

        workflow = Workflow(
            Route(condition, {True: HumanStep("Name?", name="answer"), False: lambda ctx: "wrong branch"})
        )
        paused = await workflow.run()
        done = await workflow.resume(paused.run_id, answer="Ana")

        assert done.output == "Ana"
        assert conditions == [1]


class TestInterrupts:
    @pytest.mark.asyncio
    async def test_a_question_pauses_the_run(self):
        before = []

        async def step(ctx):
            before.append(1)
            name = await ctx.interrupt("Your name?", to="boss@localhost", context="for the report")
            return f"Hello {name}"

        workflow = Workflow(lambda ctx: "start", step)
        paused = await workflow.run(run_id="r1")

        assert paused.interrupted and paused.output == "start"
        question = paused.question
        assert (question.question, question.to, question.kind, question.context) == (
            "Your name?",
            "boss@localhost",
            "input",
            "for the report",
        )
        assert question.interrupt_id.startswith("interrupt-") and question.step == "root/1"

        with pytest.raises(ValueError, match="waits for an answer"):
            await workflow.resume("r1")
        done = await workflow.resume("r1", answer="Ana")

        assert done.completed and done.output == "Hello Ana"
        assert before == [1, 1]  # the step runs again with the answer

    @pytest.mark.asyncio
    async def test_several_questions_in_one_step(self):
        async def step(ctx):
            first = await ctx.interrupt("First?")
            second = await ctx.interrupt("Second?")
            return f"{first}+{second}"

        workflow = Workflow(step)
        paused = await workflow.run()
        paused = await workflow.resume(paused.run_id, answer="a")
        assert paused.question.question == "Second?"
        done = await workflow.resume(paused.run_id, answer="b")

        assert done.output == "a+b"

    @pytest.mark.asyncio
    async def test_human_steps(self):
        workflow = Workflow(
            lambda ctx: "the draft",
            HumanStep("Comments on {output}?", name="comments"),
            HumanStep("Publish {output}?", kind="approval", name="approved"),
            Route(lambda ctx: ctx.state["approved"], {True: lambda: "published", False: lambda: "discarded"}),
        )

        paused = await workflow.run()
        assert paused.question.question == "Comments on the draft?"
        paused = await workflow.resume(paused.run_id, answer="nice")
        assert (paused.question.question, paused.question.kind) == ("Publish nice?", "approval")
        done = await workflow.resume(paused.run_id, answer="Yes, go")

        assert done.output == "published" and done.state["comments"] == "nice" and done.state["approved"] is True
        rejected = await workflow.resume(
            (await workflow.resume((await workflow.run()).run_id, answer="x")).run_id, "no"
        )
        assert rejected.output == "discarded"

    @pytest.mark.asyncio
    async def test_question_from_a_function(self):
        paused = await Workflow(HumanStep(lambda ctx: f"About {ctx.input}?")).run("cats")

        assert paused.question.question == "About cats?"


class TestCheckpoints:
    @pytest.mark.asyncio
    async def test_a_run_survives_a_restart(self):
        store = InMemoryConversationStore()
        calls = []

        def build():
            return Workflow(
                FunctionStep(lambda ctx: calls.append("first") or "first", name="first"),
                HumanStep("Go on?", kind="approval", name="go"),
                lambda ctx: calls.append("last") or f"last after {ctx.state['first']}",
                name="flow",
                store=store,
            )

        paused = await build().run(run_id="r1")
        # A new workflow object (as after a restart) with the same store
        restarted = build()
        assert [run["run_id"] for run in await restarted.list_runs("interrupted")] == ["r1"]
        done = await restarted.resume("r1", answer="yes")

        assert paused.interrupted and done.completed
        assert done.output == "last after first"
        assert calls == ["first", "last"]
        assert "workflow:flow:r1" in await store.list_conversations()
        assert await restarted.list_runs("interrupted") == []

    @pytest.mark.asyncio
    async def test_forget(self):
        store = InMemoryConversationStore()
        workflow = Workflow(lambda: 1, store=store)
        await workflow.run(run_id="r1")

        await workflow.forget("r1")

        assert await workflow.get_run("r1") is None and await store.list_conversations() == []

    @pytest.mark.asyncio
    async def test_runs_are_unique(self):
        workflow = Workflow(lambda: 1)
        done = await workflow.run(run_id="r1")

        with pytest.raises(ValueError, match="already exists"):
            await workflow.run(run_id="r1")
        with pytest.raises(KeyError):
            await workflow.resume("unknown")
        assert (await workflow.resume("r1")).output == done.output

    @pytest.mark.asyncio
    async def test_a_run_executes_once_at_a_time(self):
        gate = asyncio.Event()

        async def slow(ctx):
            await gate.wait()
            return "done"

        workflow = Workflow(slow)
        first = asyncio.create_task(workflow.run(run_id="r1"))
        await asyncio.sleep(0)
        assert workflow.is_active("r1")

        with pytest.raises(RuntimeError, match="already executing"):
            await workflow.resume("r1")
        gate.set()
        assert (await first).output == "done"
        assert not workflow.is_active("r1")

    @pytest.mark.asyncio
    async def test_events(self):
        events = []
        workflow = Workflow(lambda: 1, HumanStep("?"), on_event=lambda e: events.append((e["event"], e["path"])))

        paused = await workflow.run()
        await workflow.resume(paused.run_id, answer="a")

        assert events == [
            ("step_started", "root"),
            ("step_started", "root/0"),
            ("step_finished", "root/0"),
            ("step_started", "root/1"),
            ("interrupted", ""),
            ("step_started", "root"),
            ("step_started", "root/1"),
            ("step_finished", "root/1"),
            ("step_finished", "root"),
            ("completed", ""),
        ]

    @pytest.mark.asyncio
    async def test_errors_of_on_event_are_ignored(self):
        def broken(event):
            raise ValueError("broken")

        assert (await Workflow(lambda: 1, on_event=broken).run()).completed


class TestComposition:
    @pytest.mark.asyncio
    async def test_workflows_inside_workflows(self):
        inner = Workflow(lambda ctx: ctx.output + "b", lambda ctx: ctx.output + "c", name="inner")
        outer = Workflow(lambda ctx: "a", inner.root, Parallel(lambda ctx: ctx.output.upper(), name="p"))

        result = await outer.run()

        assert result.output == {"<lambda>": "ABC"}

    def test_a_workflow_needs_steps(self):
        with pytest.raises(ValueError):
            Workflow()

    def test_not_a_step(self):
        with pytest.raises(TypeError):
            Sequential("not a step")

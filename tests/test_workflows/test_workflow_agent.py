"""WorkflowAgent: runs for the messages it receives, questions by XMPP and restarts."""

import asyncio

import pytest
from spade.message import Message

from spade_llm.persistence import InMemoryConversationStore
from spade_llm.workflows import AgentStep, HumanStep, Workflow, WorkflowAgent
from spade_llm.workflows.agent import _WorkflowTemplate


def message(body, sender="user@localhost/r", thread="t1", message_type="llm"):
    msg = Message(to="flow@localhost", sender=sender, body=body, thread=thread)
    if message_type:
        msg.set_metadata("message_type", message_type)
    return msg


@pytest.fixture
def make_agent(monkeypatch):
    """A WorkflowAgent whose messages are captured instead of sent."""

    def make(workflow, **kwargs):
        agent = WorkflowAgent("flow@localhost", "pwd", workflow, **kwargs)
        agent.sent = []

        class Receiver:
            async def send(self, msg):
                agent.sent.append(msg)

        agent._receiver = Receiver()
        monkeypatch.setattr(agent, "is_alive", lambda: True)
        return agent

    return make


class TestRuns:
    @pytest.mark.asyncio
    async def test_a_message_is_a_run_and_the_output_the_answer(self, make_agent):
        agent = make_agent(Workflow(lambda ctx: ctx.input.upper()))

        await agent._start(message("hello"))

        (reply,) = agent.sent
        assert (str(reply.to), reply.thread, reply.body) == ("user@localhost/r", "t1", "HELLO")
        assert reply.get_metadata("message_type") == "llm"
        assert reply.get_metadata("performative") == "inform"

    @pytest.mark.asyncio
    async def test_a_failed_run_answers_the_error(self, make_agent):
        def broken(ctx):
            raise RuntimeError("boom")

        agent = make_agent(Workflow(broken, name="flow"))

        await agent._start(message("hello"))

        assert agent.sent[0].body == "Error: the workflow flow failed: RuntimeError: boom"
        assert agent.sent[0].get_metadata("performative") == "failure"

    @pytest.mark.asyncio
    async def test_steps_ask_agents_through_the_agent(self, make_agent):
        agent = make_agent(Workflow(AgentStep("writer@localhost", timeout=5)))
        task = asyncio.create_task(agent._start(message("write")))
        for _ in range(20):
            await asyncio.sleep(0)
            if agent.sent:
                break
        (request,) = agent.sent

        reply = Message(to="flow@localhost", sender="writer@localhost/x", body="written", thread=request.thread)
        reply.set_metadata("message_type", "llm")
        assert agent.requests.resolve(reply)
        await task

        assert request.body == "write" and request.thread.endswith(":writer@localhost")
        assert agent.sent[-1].body == "written"

    @pytest.mark.asyncio
    async def test_run_workflow_from_code(self, make_agent):
        agent = make_agent(Workflow(lambda ctx: ctx.input * 2))

        result = await agent.run_workflow(21)

        assert result.output == 42 and agent.sent == []

    @pytest.mark.asyncio
    async def test_ask_agent_needs_the_agent_running(self):
        with pytest.raises(RuntimeError):
            await WorkflowAgent("flow@localhost", "pwd", Workflow(lambda: 1)).ask_agent("a@localhost", "x")


class TestQuestions:
    @pytest.mark.asyncio
    async def test_a_question_goes_to_the_user_and_the_answer_resumes_the_run(self, make_agent):
        agent = make_agent(Workflow(HumanStep("Publish?", kind="approval", name="ok"), lambda ctx: f"ok={ctx.output}"))

        await agent._start(message("draft"))
        (question,) = agent.sent
        assert str(question.to) == "user@localhost/r"
        assert question.get_metadata("message_type") == "interrupt"
        assert question.get_metadata("interrupt_kind") == "approval"
        assert question.get_metadata("type") == "human_query"
        assert question.body.startswith(f"[Query {question.thread}] Publish?")
        assert agent._questions == {question.thread: question.get_metadata("conversation_id")}

        # An answer of somebody else is ignored
        await agent._answer(
            agent._questions[question.thread], message("yes", sender="intruder@localhost", thread=question.thread)
        )
        assert len(agent.sent) == 1

        await agent._answer(agent._questions[question.thread], message("yes", thread=question.thread))
        assert agent.sent[-1].body == "ok=True" and agent.sent[-1].thread == "t1"
        assert agent._questions == {}

    @pytest.mark.asyncio
    async def test_interrupt_to(self, make_agent):
        agent = make_agent(Workflow(HumanStep("Name?")), interrupt_to="boss@localhost")

        await agent._start(message("x"))

        assert str(agent.sent[0].to) == "boss@localhost"
        run = (await agent.workflow.list_runs())[0]
        assert run["question"]["to"] == "boss@localhost"

    @pytest.mark.asyncio
    async def test_the_template(self, make_agent):
        agent = make_agent(Workflow(lambda: 1))
        template = _WorkflowTemplate(agent)
        agent._questions["interrupt-1"] = "r1"
        agent.requests.expect("r1:writer@localhost", "writer@localhost")

        assert template.match(message("start"))
        assert template.match(message("answer", thread="interrupt-1", message_type=None))
        assert not template.match(message("stream", message_type="llm_stream"))
        assert not template.match(message("other", message_type=None))
        assert not template.match(message("reply", sender="writer@localhost", thread="r1:writer@localhost"))


class TestRestart:
    @pytest.mark.asyncio
    async def test_paused_runs_wait_and_executing_runs_are_resumed(self, make_agent):
        store = InMemoryConversationStore()
        gate = asyncio.Event()

        async def slow(ctx):
            await gate.wait()
            return "finished"

        def build():
            return Workflow(slow, HumanStep("Ok?"), name="flow", store=store)

        # Before the restart: one run waits for an answer, another is cut while executing
        before = make_agent(build())
        gate.set()
        await before._start(message("a", thread="ta"))
        question = before.sent[0]
        gate.clear()
        cut = asyncio.create_task(
            before.workflow.run("b", run_id="cut", origin={"sender": "user@localhost", "thread": "tb"})
        )
        await asyncio.sleep(0)
        cut.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cut

        # After the restart
        after = make_agent(build())
        gate.set()
        await after._restore()
        await asyncio.gather(*after._tasks)

        # The resumed run asked its question too
        resumed_question = after.sent[0]
        assert resumed_question.get_metadata("conversation_id") == "cut"
        assert after._questions == {
            question.thread: question.get_metadata("conversation_id"),
            resumed_question.thread: "cut",
        }
        await after._answer(after._questions[question.thread], message("yes", thread=question.thread))
        assert after.sent[-1].body == "yes" and after.sent[-1].thread == "ta"

    @pytest.mark.asyncio
    async def test_without_store_there_is_nothing_to_restore(self, make_agent):
        agent = make_agent(Workflow(lambda: 1))
        await agent._restore()
        assert agent._tasks == set()

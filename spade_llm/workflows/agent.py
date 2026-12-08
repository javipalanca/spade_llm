"""A workflow as an agent: each message it receives is a run, and its output the answer."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Set

from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import BaseTemplate

from ..interrupts import PendingInterrupt
from ..multiagent.directory import AgentCard, AgentDirectory
from ..multiagent.requests import (
    DEFAULT_REQUEST_TIMEOUT,
    ReplyReceiver,
    ReplyTemplate,
    RequestTracker,
    bare_jid,
    request_thread,
    send_request,
)
from ..tracing import inject_trace_context
from .workflow import COMPLETED, INTERRUPTED, RUNNING, Workflow, WorkflowQuestion, WorkflowResult

logger = logging.getLogger("spade_llm.workflows")


class _WorkflowTemplate(BaseTemplate):
    """The messages that start a run (``message_type="llm"``) and the answers to its questions."""

    def __init__(self, agent: "WorkflowAgent"):
        self.agent = agent

    def match(self, message: Message) -> bool:
        if self.agent.requests.is_reply(message):
            return False
        if message.thread and message.thread in self.agent._questions:
            return True
        return message.get_metadata("message_type") == "llm"


class _WorkflowBehaviour(CyclicBehaviour):
    """Starts a run for each message, and resumes the runs whose question is answered."""

    async def run(self) -> None:
        msg = await self.receive(timeout=10)
        if msg is None:
            return
        agent: "WorkflowAgent" = self.agent
        run_id = agent._questions.get(msg.thread or "")
        if run_id is not None:
            agent._spawn(agent._answer(run_id, msg))
        elif msg.body:
            agent._spawn(agent._start(msg))


def _origin(msg: Message) -> Dict[str, Any]:
    return {
        "sender": str(msg.sender) if msg.sender else None,
        "thread": msg.thread,
        "metadata": dict(msg.metadata or {}),
    }


class WorkflowAgent(Agent):
    """
    A workflow served as an agent.

    Each message it receives (``message_type="llm"``, as an ``LLMAgent`` or a
    ``ChatAgent`` send) starts a run with the body as input, and the output of the
    run is the answer (in the thread of the message). So other agents use it like
    any agent: from a ``ChatAgent``, an ``AgentTool``, a coordinator...

    The steps ask agents through this agent. The questions of the steps
    (``ctx.interrupt()``, :class:`HumanStep`) are sent by XMPP (like the interrupts of
    an ``LLMAgent``, so a ``ChatAgent`` or the human expert web interface answer
    them), and the run goes on when the answer arrives. With a ``store`` in the
    workflow, the runs survive a restart: the paused ones wait for their answer, and
    the ones that were executing are resumed when the agent starts.

    Example:
        ```python
        workflow = Workflow(
            AgentStep("researcher@localhost", name="notes"),
            AgentStep("writer@localhost", prompt="Write a post with these notes: {notes}"),
            name="blog",
        )
        agent = WorkflowAgent("blog@localhost", "pwd", workflow)
        await agent.start()
        ```
    """

    def __init__(
        self,
        jid: str,
        password: str,
        workflow: Workflow,
        interrupt_to: Optional[str] = None,
        description: str = "",
        skills: Optional[List[str]] = None,
        directory: bool = False,
        **kwargs: Any,
    ):
        """
        Args:
            jid: The JID of the agent.
            password: Its password.
            workflow: The workflow it runs.
            interrupt_to: Who gets the questions of the steps (default: whoever sent
                the message of the run).
            description: What it does (for its card in the directory).
            skills: Keywords of what it can do (for its card).
            directory: Publish its card in the directory of agents.
            **kwargs: Other arguments of ``spade.agent.Agent``.
        """
        super().__init__(jid, password, **kwargs)
        self.workflow = workflow
        self.interrupt_to = interrupt_to
        self.description = description or f"Runs the workflow {workflow.name}"
        self.skills = list(skills or [])
        self.requests = RequestTracker()
        self.directory: Optional[AgentDirectory] = None
        self._directory_option = directory
        self._card_published = False
        self._receiver: Optional[ReplyReceiver] = None
        #: Questions waiting for their answer: interrupt id (thread) → run id
        self._questions: Dict[str, str] = {}
        self._tasks: Set[asyncio.Task] = set()

    async def setup(self) -> None:
        self._receiver = ReplyReceiver(self.requests)
        self.add_behaviour(self._receiver, ReplyTemplate(self.requests))
        self.add_behaviour(_WorkflowBehaviour(), _WorkflowTemplate(self))
        await self._restore()
        if self._directory_option:
            await self.publish_card()

    # ------------------------------------------------------------------
    # Directory
    # ------------------------------------------------------------------

    def card(self) -> AgentCard:
        """The card of the agent: its JID, description and skills."""
        return AgentCard(jid=str(self.jid.bare), description=self.description, skills=list(self.skills))

    async def publish_card(self) -> bool:
        """Publish the card in the directory of agents (errors are logged)."""
        if self.directory is None:
            self.directory = AgentDirectory(self)
        try:
            self._card_published = await self.directory.publish(self.card())
        except Exception as e:
            logger.warning("The card of %s could not be published: %s", self.jid.bare, e)
            self._card_published = False
        return self._card_published

    async def stop(self, timeout: float = 5.0) -> None:
        """Stop the agent; the runs executing are cancelled (and resumed at the next start)."""
        if self._card_published and self.directory is not None and self.is_alive():
            try:
                await self.directory.remove()
            except Exception as e:
                logger.warning("The card of %s could not be removed: %s", self.jid.bare, e)
            self._card_published = False
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await super().stop(timeout)

    # ------------------------------------------------------------------
    # Requests to other agents
    # ------------------------------------------------------------------

    async def ask_agent(
        self,
        to: str,
        body: str,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        thread: Optional[str] = None,
    ) -> Optional[str]:
        """
        Send a message to an agent and wait for its answer (the steps ask so).

        Returns:
            The text of the answer, or ``None`` if it did not arrive in time.
        """
        if self._receiver is None:
            raise RuntimeError("ask_agent() needs the agent to be running")
        reply = await send_request(
            self.requests, self._receiver.send, str(to), body, thread or request_thread(None, str(to)), timeout
        )
        return None if reply is None else (reply.body or "")

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    async def run_workflow(self, input: Any, state: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """Run the workflow from code (its questions are sent to ``interrupt_to``)."""
        result = await self.workflow.run(input, state=state, requester=self.ask_agent)
        await self._after(result)
        return result

    def _spawn(self, coroutine: Any) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _start(self, msg: Message) -> None:
        logger.info("%s: new run of %s for %s", self.jid.bare, self.workflow.name, msg.sender)
        result = await self.workflow.run(msg.body, requester=self.ask_agent, origin=_origin(msg))
        await self._after(result)

    async def _answer(self, run_id: str, msg: Message) -> None:
        checkpoint = await self.workflow.get_run(run_id)
        question = (checkpoint or {}).get("question")
        if not checkpoint or checkpoint.get("status") != INTERRUPTED or not question:
            self._questions.pop(msg.thread, None)
            return
        if question.get("interrupt_id") != msg.thread:
            return
        asked = question.get("to") or ""
        if asked and bare_jid(msg.sender) != bare_jid(asked):
            logger.warning("Ignoring the answer of %s to %s (asked: %s)", msg.sender, msg.thread, asked)
            return
        if self.workflow.is_active(run_id):
            return
        del self._questions[msg.thread]
        result = await self.workflow.resume(run_id, answer=msg.body or "", requester=self.ask_agent)
        await self._after(result)

    async def _after(self, result: WorkflowResult) -> None:
        """Send the question of a paused run, or the answer of a finished one."""
        checkpoint = await self.workflow.get_run(result.run_id) or {}
        origin = checkpoint.get("origin") or {}
        if result.interrupted and result.question is not None:
            await self._ask(result, checkpoint, origin)
            return
        if not origin.get("sender"):
            return  # a run started from code: nobody to answer
        if result.status == COMPLETED:
            body = "" if result.output is None else str(result.output)
        else:
            body = f"Error: the workflow {self.workflow.name} failed: {result.error}"
        reply = Message(to=origin["sender"], body=body, thread=origin.get("thread"))
        reply.set_metadata("message_type", "llm")
        reply.set_metadata("performative", "inform" if result.completed else "failure")
        inject_trace_context(reply)
        await self._send(reply)

    async def _ask(self, result: WorkflowResult, checkpoint: Dict[str, Any], origin: Dict[str, Any]) -> None:
        question: WorkflowQuestion = result.question
        to = question.to or self.interrupt_to or origin.get("sender")
        if not to:
            logger.warning("Run %s waits for an answer but there is nobody to ask", result.run_id)
            return
        if question.to != to:
            # Who is asked is saved, so only that one can answer (also after a restart)
            question.to = to
            checkpoint["question"] = question.to_dict()
            await self.workflow._save(checkpoint)
        self._questions[question.interrupt_id] = result.run_id
        pending = PendingInterrupt(
            interrupt_id=question.interrupt_id,
            conversation_id=result.run_id,
            tool_call_id=question.key,
            tool_name=question.step,
            question=question.question,
            to=to,
            kind=question.kind,
            context=question.context,
        )
        msg = Message(to=to, thread=question.interrupt_id, body=pending.format_question())
        msg.set_metadata("message_type", "interrupt")
        msg.set_metadata("interrupt_id", question.interrupt_id)
        msg.set_metadata("interrupt_kind", question.kind)
        msg.set_metadata("conversation_id", result.run_id)
        # Understood by the human expert web interface
        msg.set_metadata("type", "human_query")
        msg.set_metadata("query_id", question.interrupt_id)
        inject_trace_context(msg)
        logger.info("Run %s of %s asks %s (%s)", result.run_id, self.workflow.name, to, question.interrupt_id)
        await self._send(msg)

    async def _send(self, msg: Message) -> None:
        if self._receiver is None:
            raise RuntimeError("The agent is not running")
        await self._receiver.send(msg)

    async def _restore(self) -> None:
        """The runs saved before a restart: wait for the answers, and resume the executing ones."""
        if self.workflow.store is None:
            return
        try:
            runs = await self.workflow.list_runs()
        except Exception:
            logger.exception("Could not load the runs of the workflow %s", self.workflow.name)
            return
        for checkpoint in runs:
            question = checkpoint.get("question")
            if checkpoint.get("status") == INTERRUPTED and question:
                self._questions[question["interrupt_id"]] = checkpoint["run_id"]
            elif checkpoint.get("status") == RUNNING and not self.workflow.is_active(checkpoint["run_id"]):
                logger.info("Resuming the run %s of %s", checkpoint["run_id"], self.workflow.name)
                self._spawn(self._resume(checkpoint["run_id"]))

    async def _resume(self, run_id: str) -> None:
        result = await self.workflow.resume(run_id, requester=self.ask_agent)
        await self._after(result)

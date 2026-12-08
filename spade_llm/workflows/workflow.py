"""Workflows: fixed steps with a shared state, saved after each step and resumable."""

import asyncio
import copy
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..interrupts import is_approval, new_interrupt_id
from ..multiagent.requests import DEFAULT_REQUEST_TIMEOUT, bare_jid
from ..persistence.base import ConversationStore
from .steps import Sequential, Step, StepFailed, StepLike, as_step

logger = logging.getLogger("spade_llm.workflows")

RUNNING = "running"
COMPLETED = "completed"
INTERRUPTED = "interrupted"
FAILED = "failed"

#: Sends a message to an agent and waits for its answer: ``(to, body, timeout, thread) -> answer``
Requester = Callable[[str, str, Optional[float], str], Awaitable[Optional[str]]]

_NO_ANSWER = object()


class WorkflowInterrupted(Exception):
    """Raised by ``ctx.interrupt()`` to pause the run until the question is answered."""

    def __init__(self, key: str, question: str, to: Optional[str], kind: str, context: Optional[str], step: str):
        super().__init__(question)
        self.key = key
        self.question = question
        self.to = to
        self.kind = kind
        self.context = context
        self.step = step


@dataclass
class WorkflowQuestion:
    """The question a paused run waits for."""

    interrupt_id: str
    #: Where the answer is kept in the run (the step and the number of its question)
    key: str
    question: str
    to: Optional[str] = None
    kind: str = "input"
    context: Optional[str] = None
    #: The path of the step that asks
    step: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowQuestion":
        return cls(**data)


@dataclass
class WorkflowResult:
    """How a run of a workflow ended (for now)."""

    run_id: str
    #: ``"completed"``, ``"interrupted"`` (waiting for an answer) or ``"failed"``
    status: str
    #: The output of the workflow (of its last step, or ``state[output_key]``)
    output: Any
    state: Dict[str, Any]
    #: The question a paused run waits for
    question: Optional[WorkflowQuestion] = None
    #: The error of a failed run
    error: Optional[str] = None

    @property
    def completed(self) -> bool:
        return self.status == COMPLETED

    @property
    def interrupted(self) -> bool:
        return self.status == INTERRUPTED

    @property
    def failed(self) -> bool:
        return self.status == FAILED


class StepContext:
    """
    What a step (and the functions of the user) can see and do.

    Attributes:
        run_id: The run.
        path: The place of the step in the workflow.
        state: The state shared by all the steps (saved after each step).
    """

    def __init__(self, run: "WorkflowRun", path: str):
        self._run = run
        self.run_id = run.run_id
        self.path = path
        self.state = run.state
        self._questions = 0

    @property
    def input(self) -> Any:
        """The input of the run."""
        return self.state.get("input")

    @property
    def output(self) -> Any:
        """The output of the last step (the input at the start)."""
        return self.state.get("output")

    @property
    def origin(self) -> Dict[str, Any]:
        """The message that started the run, in a ``WorkflowAgent`` (sender, thread, metadata)."""
        return self._run.checkpoint.get("origin") or {}

    async def ask_agent(
        self,
        jid: str,
        message: str,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        keep_context: bool = True,
    ) -> str:
        """
        Ask an agent and wait for its answer.

        Args:
            jid: The JID of the agent.
            message: The message.
            timeout: Seconds to wait (without an answer the step fails).
            keep_context: Ask in the thread of the run with that agent, so it
                remembers the previous questions of the run.

        Raises:
            StepFailed: There is no agent to send it, or the answer did not arrive.
        """
        requester = self._run.requester
        if requester is None:
            raise StepFailed("This run cannot ask agents: run it in a WorkflowAgent or give it a requester")
        thread = f"{self.run_id}:{bare_jid(jid)}"
        if not keep_context:
            thread += f":{uuid.uuid4().hex[:8]}"
        answer = await requester(str(jid), str(message), timeout, thread)
        if answer is None:
            raise StepFailed(f"{jid} did not answer within {timeout} seconds")
        return answer

    async def interrupt(
        self,
        question: str,
        to: Optional[str] = None,
        kind: str = "input",
        context: Optional[str] = None,
    ) -> Any:
        """
        Ask someone and pause the run until the answer arrives.

        The first time, the run is paused (and saved): nothing waits in memory. When
        the answer arrives, the step runs again from the start and this time
        ``interrupt()`` returns the answer. So the code of the step before the
        question must be safe to run twice.

        Args:
            question: The question.
            to: Who is asked (default: the ``interrupt_to`` of the agent, or whoever
                started the run).
            kind: ``"input"`` or ``"approval"``.
            context: Extra information for whoever answers.
        """
        self._questions += 1
        key = f"{self.path}#ask{self._questions}"
        answers = self._run.checkpoint["answers"]
        if key in answers:
            return answers[key]
        raise WorkflowInterrupted(key, question, to, kind, context, self.path)

    async def approve(self, question: str, to: Optional[str] = None, context: Optional[str] = None) -> bool:
        """Ask for approval (pausing the run): whether the answer approves (``yes``, ``ok``...)."""
        return is_approval(await self.interrupt(question, to=to, kind="approval", context=context))


class WorkflowRun:
    """A run of a workflow while it executes: its checkpoint and how to reach the agents."""

    def __init__(self, workflow: "Workflow", checkpoint: Dict[str, Any], requester: Optional[Requester]):
        self.workflow = workflow
        self.checkpoint = checkpoint
        self.requester = requester
        self._lock = asyncio.Lock()

    @property
    def run_id(self) -> str:
        return self.checkpoint["run_id"]

    @property
    def state(self) -> Dict[str, Any]:
        return self.checkpoint["state"]

    def context(self, path: str) -> StepContext:
        return StepContext(self, path)

    def is_done(self, path: str) -> bool:
        return path in self.checkpoint["done"]

    def result_of(self, path: str) -> Any:
        return self.checkpoint["done"][path]

    async def decide(self, key: str, choose: Callable[[], Any]) -> Any:
        """A decision (a route, the end of a loop): taken once, and the same when resumed."""
        decisions = self.checkpoint["decisions"]
        if key not in decisions:
            value = choose()
            if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
                value = await value
            decisions[key] = value
            await self.save()
        return decisions[key]

    async def finish(self, step: Step, path: str, result: Any) -> None:
        """A step is done: save its output."""
        self.checkpoint["done"][path] = result
        if step.output_key:
            self.state[step.output_key] = result
        if result is not None:
            self.state["output"] = result
        self.event("step_finished", path, step)
        await self.save()

    def event(self, name: str, path: str = "", step: Optional[Step] = None) -> None:
        self.workflow._event({"event": name, "run_id": self.run_id, "path": path, "step": step.name if step else None})

    async def save(self) -> None:
        async with self._lock:
            self.checkpoint["updated_at"] = time.time()
            await self.workflow._save(self.checkpoint)


class Workflow:
    """
    Fixed steps with a shared state: the order does not depend on an LLM.

    The steps are functions, agents (asked by XMPP), questions to people, and the
    steps that combine them: :class:`Sequential`, :class:`Parallel`, :class:`Loop`
    and :class:`Route` (also other workflows: use their ``root``). The progress is
    saved after each step (in a ``ConversationStore``, if given), so a run can be
    resumed: after a question to a person (``ctx.interrupt()``, :class:`HumanStep`),
    after an error, or after a restart of the agent.

    Example:
        ```python
        workflow = Workflow(
            AgentStep("researcher@localhost", name="notes"),
            AgentStep("writer@localhost", prompt="Write a post with these notes: {notes}", name="draft"),
            name="blog",
        )
        # ``requester``: how the steps ask agents, e.g. ``ask_agent`` of a running LLMAgent
        result = await workflow.run("SPADE agents", requester=assistant.ask_agent)
        ```

    A :class:`~spade_llm.workflows.WorkflowAgent` runs it for the messages it receives.
    """

    def __init__(
        self,
        *steps: StepLike,
        name: str = "workflow",
        store: Optional[ConversationStore] = None,
        output_key: Optional[str] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        """
        Args:
            *steps: The steps, run one after another (or one step, e.g. a ``Loop``).
            name: The name of the workflow (its runs are saved as ``workflow:<name>:<run>``).
            store: Where the runs are saved (default: only in memory).
            output_key: The output of the workflow is ``state[output_key]``
                (default: the output of the last step).
            on_event: Called with each event of the runs (``step_started``,
                ``step_finished``, ``interrupted``, ``completed``, ``failed``).
        """
        if not steps:
            raise ValueError("A workflow needs at least one step")
        self.root: Step = as_step(steps[0]) if len(steps) == 1 else Sequential(*steps, name=name)
        self.name = name
        self.store = store
        self.output_key = output_key
        self.on_event = on_event
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._active: set = set()

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    async def run(
        self,
        input: Any = "",
        state: Optional[Dict[str, Any]] = None,
        run_id: Optional[str] = None,
        requester: Optional[Requester] = None,
        origin: Optional[Dict[str, Any]] = None,
    ) -> WorkflowResult:
        """
        Run the workflow.

        Args:
            input: The input (``ctx.input``, and the output before the first step).
            state: Initial values of the state.
            run_id: The id of the run (default: a new one).
            requester: How the steps ask agents (``WorkflowAgent`` gives its own).
            origin: Data of who started the run (a ``WorkflowAgent`` keeps the message).

        Returns:
            The result: completed, interrupted (waiting for an answer) or failed.
        """
        run_id = run_id or uuid.uuid4().hex[:16]
        if run_id in self._runs or await self._load(run_id) is not None:
            raise ValueError(f"The run {run_id} already exists: resume it")
        checkpoint = {
            "workflow": self.name,
            "run_id": run_id,
            "status": RUNNING,
            "state": {**(state or {}), "input": input, "output": input},
            "done": {},
            "decisions": {},
            "answers": {},
            "question": None,
            "error": None,
            "origin": origin or {},
            "created_at": time.time(),
        }
        return await self._execute(checkpoint, requester)

    async def resume(
        self, run_id: str, answer: Any = _NO_ANSWER, requester: Optional[Requester] = None
    ) -> WorkflowResult:
        """
        Go on with a run: with the answer to its question, after an error, or after
        a restart. The steps that are done are not run again.

        Args:
            run_id: The run.
            answer: The answer to the question of an interrupted run.
            requester: How the steps ask agents.
        """
        checkpoint = await self.get_run(run_id)
        if checkpoint is None:
            raise KeyError(f"No run {run_id} of the workflow {self.name}")
        if checkpoint["status"] == COMPLETED:
            return self._result(checkpoint)
        if checkpoint["status"] == INTERRUPTED:
            if answer is _NO_ANSWER:
                raise ValueError(f"The run {run_id} waits for an answer: resume(run_id, answer=...)")
            question = WorkflowQuestion.from_dict(checkpoint["question"])
            checkpoint["answers"][question.key] = answer
            checkpoint["question"] = None
        checkpoint["status"] = RUNNING
        checkpoint["error"] = None
        return await self._execute(checkpoint, requester)

    async def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """The checkpoint of a run (``None`` if it is unknown)."""
        if run_id in self._runs:
            return self._runs[run_id]
        checkpoint = await self._load(run_id)
        if checkpoint is not None:
            self._runs[run_id] = checkpoint
        return checkpoint

    async def list_runs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """The checkpoints of the runs (of one status, or all)."""
        run_ids = set(self._runs)
        if self.store is not None:
            prefix = self._key("")
            run_ids |= {key[len(prefix) :] for key in await self.store.list_conversations() if key.startswith(prefix)}
        runs = [await self.get_run(run_id) for run_id in sorted(run_ids)]
        return [run for run in runs if run is not None and (status is None or run["status"] == status)]

    async def forget(self, run_id: str) -> None:
        """Delete a run (from memory and the store)."""
        self._runs.pop(run_id, None)
        if self.store is not None:
            await self.store.delete(self._key(run_id))

    def is_active(self, run_id: str) -> bool:
        """Whether a run is executing now."""
        return run_id in self._active

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _execute(self, checkpoint: Dict[str, Any], requester: Optional[Requester]) -> WorkflowResult:
        run_id = checkpoint["run_id"]
        if run_id in self._active:
            raise RuntimeError(f"The run {run_id} is already executing")
        self._active.add(run_id)
        self._runs[run_id] = checkpoint
        run = WorkflowRun(self, checkpoint, requester)
        try:
            await run.save()
            try:
                await self.root.run(run, "root")
                checkpoint["status"] = COMPLETED
            except WorkflowInterrupted as interrupted:
                question = WorkflowQuestion(
                    interrupt_id=new_interrupt_id(),
                    key=interrupted.key,
                    question=interrupted.question,
                    to=interrupted.to,
                    kind=interrupted.kind,
                    context=interrupted.context,
                    step=interrupted.step,
                )
                checkpoint["status"] = INTERRUPTED
                checkpoint["question"] = question.to_dict()
            except Exception as e:
                logger.warning("Run %s of the workflow %s failed: %s", run_id, self.name, e, exc_info=True)
                checkpoint["status"] = FAILED
                checkpoint["error"] = f"{type(e).__name__}: {e}"
            run.event(checkpoint["status"])
            await run.save()
        finally:
            self._active.discard(run_id)
        return self._result(checkpoint)

    def _result(self, checkpoint: Dict[str, Any]) -> WorkflowResult:
        state = checkpoint["state"]
        output = state.get(self.output_key) if self.output_key else state.get("output")
        question = checkpoint.get("question")
        return WorkflowResult(
            run_id=checkpoint["run_id"],
            status=checkpoint["status"],
            output=output,
            state=copy.deepcopy(state),
            question=WorkflowQuestion.from_dict(question) if question else None,
            error=checkpoint.get("error"),
        )

    def _key(self, run_id: str) -> str:
        return f"workflow:{self.name}:{run_id}"

    async def _save(self, checkpoint: Dict[str, Any]) -> None:
        if self.store is not None:
            await self.store.save(self._key(checkpoint["run_id"]), checkpoint)

    async def _load(self, run_id: str) -> Optional[Dict[str, Any]]:
        if self.store is None:
            return None
        return await self.store.load(self._key(run_id))

    def _event(self, event: Dict[str, Any]) -> None:
        logger.debug("Workflow %s: %s", self.name, event)
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                logger.exception("Error in on_event of the workflow %s", self.name)

"""The steps of a workflow: functions, agents, people, and steps made of other steps."""

import asyncio
import inspect
import logging
import string
from typing import Any, Callable, Dict, Hashable, List, Mapping, Optional, Union

from ..multiagent.requests import DEFAULT_REQUEST_TIMEOUT

logger = logging.getLogger("spade_llm.workflows")

#: The output of a step is saved in ``state[<name of the step>]`` (``output_key=DEFAULT``)
DEFAULT = "__default__"

StepLike = Union["Step", Callable[..., Any]]


class StepFailed(Exception):
    """A step could not do its work (e.g. an agent did not answer in time)."""


async def call(function: Callable[..., Any], ctx: Any) -> Any:
    """Call a function of the user with the context of the step (or without arguments)."""
    try:
        takes_context = bool(inspect.signature(function).parameters)
    except (TypeError, ValueError):  # builtins without a signature
        takes_context = True
    result = function(ctx) if takes_context else function()
    if inspect.isawaitable(result):
        result = await result
    return result


def as_step(step: StepLike) -> "Step":
    """A step, or a function made a :class:`FunctionStep`."""
    if isinstance(step, Step):
        return step
    if callable(step):
        return FunctionStep(step)
    raise TypeError(f"Not a step: {step!r}")


class Step:
    """
    A step of a workflow.

    A step gets the shared state through its context (``ctx.state``), does its work
    and returns its output. The output is saved in ``state[output_key]`` and is the
    ``output`` of the workflow so far (``ctx.output``), the input of the next step.
    Once a step is done it is not run again, also when the workflow is resumed after
    a restart or an interrupt.

    Subclasses implement :meth:`execute`.
    """

    def __init__(self, name: str, output_key: Optional[str] = DEFAULT):
        """
        Args:
            name: The name of the step (in the logs and the checkpoints).
            output_key: Where its output is saved in the state (default: its name;
                ``None``: not saved, it is only the ``output``).
        """
        self.name = name
        self.output_key = name if output_key == DEFAULT else output_key

    async def execute(self, run: Any, path: str) -> Any:
        """Do the work of the step (``run`` is the running workflow, ``path`` the place of the step)."""
        raise NotImplementedError

    async def run(self, run: Any, path: str) -> Any:
        """Run the step, unless it is done (then its output is the one saved)."""
        if run.is_done(path):
            return run.result_of(path)
        run.event("step_started", path, self)
        result = await self.execute(run, path)
        await run.finish(self, path, result)
        return result

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class FunctionStep(Step):
    """
    A Python function as a step (sync or async).

    The function gets the context of the step (``ctx.state``, ``ctx.output``,
    ``ctx.input``, ``ctx.ask_agent()``, ``ctx.interrupt()``...) if it has a
    parameter. Its return value is the output of the step; ``None`` keeps the
    previous output (for functions that only change the state).

    Example:
        ```python
        def word_count(ctx):
            return len(ctx.output.split())

        Sequential(AgentStep("writer@localhost"), FunctionStep(word_count, name="words"))
        ```
    """

    def __init__(
        self,
        function: Callable[..., Any],
        name: Optional[str] = None,
        output_key: Optional[str] = DEFAULT,
    ):
        super().__init__(name or getattr(function, "__name__", "function"), output_key)
        self.function = function

    async def execute(self, run: Any, path: str) -> Any:
        return await call(self.function, run.context(path))


class _Fields(dict):
    """Keeps the ``{field}`` of a template that is not in the state."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def render(template: str, values: Mapping[str, Any]) -> str:
    """A template ``"... {key} ..."`` filled with the values of the state."""
    fields = [name for _, name, _, _ in string.Formatter().parse(template) if name]
    if not fields:
        return template
    return template.format_map(_Fields({k: v for k, v in values.items() if isinstance(k, str)}))


class AgentStep(Step):
    """
    Another agent as a step: it is asked by XMPP and its answer is the output.

    The message is ``prompt`` (a template filled with the state, e.g.
    ``"Review this text: {draft}"``, or a function of the context), or the output
    of the previous step. The questions of a run to the same agent share a thread,
    so the agent keeps the context (e.g. in a loop of drafts and reviews).

    Example:
        ```python
        Sequential(
            AgentStep("researcher@localhost", name="notes"),
            AgentStep("writer@localhost", prompt="Write a post with these notes: {notes}", name="draft"),
        )
        ```
    """

    def __init__(
        self,
        jid: str,
        prompt: Union[str, Callable[..., Any], None] = None,
        name: Optional[str] = None,
        output_key: Optional[str] = DEFAULT,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        keep_context: bool = True,
    ):
        """
        Args:
            jid: The JID of the agent.
            prompt: The message: a template with ``{keys}`` of the state, or a
                function of the context. Default: the output of the previous step.
            name: The name of the step (default: the name of the agent).
            output_key: Where its answer is saved in the state (default: the name).
            timeout: Seconds to wait for the answer; without it the step fails.
            keep_context: Ask in the same thread in all the run.
        """
        self.jid = str(jid)
        super().__init__(name or self.jid.split("@", 1)[0], output_key)
        self.prompt = prompt
        self.timeout = timeout
        self.keep_context = keep_context

    async def message(self, ctx: Any) -> str:
        """The message for the agent."""
        if callable(self.prompt):
            return str(await call(self.prompt, ctx))
        if self.prompt is not None:
            return render(self.prompt, {"input": ctx.input, "output": ctx.output, **ctx.state})
        return "" if ctx.output is None else str(ctx.output)

    async def execute(self, run: Any, path: str) -> Any:
        ctx = run.context(path)
        message = await self.message(ctx)
        return await ctx.ask_agent(self.jid, message, timeout=self.timeout, keep_context=self.keep_context)


class HumanStep(Step):
    """
    A question to a person: the workflow pauses until the answer arrives.

    With ``kind="approval"`` the output is ``True`` if the answer approves (``yes``,
    ``ok``...) and ``False`` otherwise; a :class:`Route` can follow it. The question
    is a template filled with the state.

    Example:
        ```python
        Sequential(
            AgentStep("writer@localhost", name="draft"),
            HumanStep("Publish this post?\\n\\n{draft}", kind="approval", name="approved"),
            Route(lambda ctx: ctx.state["approved"], {True: publish, False: discard}),
        )
        ```
    """

    def __init__(
        self,
        question: Union[str, Callable[..., Any]],
        to: Optional[str] = None,
        kind: str = "input",
        name: str = "human",
        output_key: Optional[str] = DEFAULT,
    ):
        """
        Args:
            question: The question (a template of the state, or a function of the context).
            to: Who is asked (default: the ``interrupt_to`` of the agent, or whoever
                started the run).
            kind: ``"input"`` (free answer) or ``"approval"`` (yes/no).
            name: The name of the step.
            output_key: Where the answer is saved in the state (default: the name).
        """
        super().__init__(name, output_key)
        self.question = question
        self.to = to
        self.kind = kind

    async def execute(self, run: Any, path: str) -> Any:
        ctx = run.context(path)
        if callable(self.question):
            question = str(await call(self.question, ctx))
        else:
            question = render(self.question, {"input": ctx.input, "output": ctx.output, **ctx.state})
        if self.kind == "approval":
            return await ctx.approve(question, to=self.to)
        return await ctx.interrupt(question, to=self.to)


class Sequential(Step):
    """Steps one after another; the output is the one of the last step."""

    def __init__(self, *steps: StepLike, name: str = "sequential", output_key: Optional[str] = None):
        super().__init__(name, output_key)
        if len(steps) == 1 and isinstance(steps[0], (list, tuple)):
            steps = tuple(steps[0])
        self.steps: List[Step] = [as_step(step) for step in steps]

    async def execute(self, run: Any, path: str) -> Any:
        result = run.context(path).output
        for index, step in enumerate(self.steps):
            result = await step.run(run, f"{path}/{index}")
        return result


class Parallel(Step):
    """
    Steps at the same time; the output is a dict with the output of each one (by
    its ``output_key``, or its name).

    If a step fails or asks a question, the others finish first (their outputs are
    saved), so a resumed run does not repeat them.
    """

    def __init__(self, *steps: StepLike, name: str = "parallel", output_key: Optional[str] = None):
        super().__init__(name, output_key)
        if len(steps) == 1 and isinstance(steps[0], (list, tuple)):
            steps = tuple(steps[0])
        self.steps: List[Step] = [as_step(step) for step in steps]

    async def execute(self, run: Any, path: str) -> Dict[str, Any]:
        results = await asyncio.gather(
            *(step.run(run, f"{path}/{index}") for index, step in enumerate(self.steps)),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return {step.output_key or step.name: result for step, result in zip(self.steps, results)}


class Loop(Step):
    """
    A step repeated until a condition holds, or ``max_iterations`` times.

    ``until`` gets the context after each iteration (``ctx.output`` is the output of
    the iteration). The output of the loop is the one of its last iteration.

    Example:
        ```python
        Loop(
            Sequential(
                AgentStep("writer@localhost", prompt="Improve the text with this review: {output}", name="draft"),
                AgentStep("critic@localhost", prompt="Review this text: {draft}", name="review"),
            ),
            until=lambda ctx: "APPROVED" in ctx.state["review"],
            max_iterations=3,
        )
        ```
    """

    def __init__(
        self,
        body: StepLike,
        until: Optional[Callable[..., Any]] = None,
        max_iterations: int = 10,
        name: str = "loop",
        output_key: Optional[str] = None,
    ):
        """
        Args:
            body: The step repeated (use ``Sequential`` for several).
            until: Stops when it returns something true (sync or async).
            max_iterations: The most iterations (it stops then even if ``until`` does not hold).
            name: The name of the step.
            output_key: Where the output is saved in the state.
        """
        super().__init__(name, output_key)
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self.body = as_step(body)
        self.until = until
        self.max_iterations = max_iterations

    async def execute(self, run: Any, path: str) -> Any:
        result = run.context(path).output
        for iteration in range(self.max_iterations):
            result = await self.body.run(run, f"{path}/{iteration}")
            run.state[f"{self.name}_iterations"] = iteration + 1
            if self.until is not None:

                async def check() -> bool:
                    return bool(await call(self.until, run.context(path)))

                if await run.decide(f"{path}#until{iteration}", check):
                    break
        return result


class Route(Step):
    """
    One of several branches, chosen by a condition.

    ``condition`` gets the context and returns the key of a branch (e.g. ``True`` or
    ``False``, or a name). Without a branch for the key, ``default`` is run; without
    ``default``, the step does nothing (the output does not change). The choice is
    saved, so a resumed run follows the same branch.

    Example:
        ```python
        Route(
            lambda ctx: "refund" if "refund" in ctx.input.lower() else "other",
            {"refund": AgentStep("billing@localhost"), "other": AgentStep("support@localhost")},
        )
        ```
    """

    def __init__(
        self,
        condition: Callable[..., Any],
        routes: Mapping[Hashable, StepLike],
        default: Optional[StepLike] = None,
        name: str = "route",
        output_key: Optional[str] = None,
    ):
        super().__init__(name, output_key)
        self.condition = condition
        self.routes: Dict[Hashable, Step] = {key: as_step(step) for key, step in routes.items()}
        self.default = as_step(default) if default is not None else None

    def branch(self, key: Any) -> Optional[Step]:
        if key in self.routes:
            return self.routes[key]
        return self.default

    async def execute(self, run: Any, path: str) -> Any:
        key = await run.decide(f"{path}#route", lambda: call(self.condition, run.context(path)))
        if isinstance(key, list):  # a decision read back from JSON
            key = tuple(key)
        step = self.branch(key)
        if step is None:
            logger.info("Route %s: no branch for %r", path, key)
            return None
        branch = "default" if key not in self.routes else repr(key)
        return await step.run(run, f"{path}/{branch}")

"""Execution of the tool calls of an LLMBehaviour: hooks, tracing, approvals and resumes."""

import asyncio
import json
import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..context import ContextManager
from ..events import no_publish, preview
from ..hooks import CallbackContext, run_after_hooks, run_before_hooks
from ..interrupts import Interrupt, is_approval
from ..multiagent.handoff import ConversationHandedOff, Handoff, ToolHandedOff
from ..structured_output import ReadyForStructuredOutputTool
from ..tools import LLMTool
from ..tools.function_tool import ToolContext
from ..tracing import set_error, start_span
from ..utils.conversation_utils import get_current_conversation_id
from .interrupts import ConversationInterrupted, ToolInterrupted

logger = logging.getLogger("spade_llm.behaviour")

#: (tool name, tool call id, result)
ToolResult = Tuple[str, str, Any]


def needs_approval(tool: LLMTool, arguments: Dict[str, Any]) -> bool:
    checker = getattr(tool, "needs_approval", None)
    return bool(checker(arguments)) if callable(checker) else False


def parse_arguments(arguments: Any) -> Dict[str, Any]:
    """The arguments of a tool call of the history (they may be a JSON string)."""
    if not isinstance(arguments, str):
        return arguments or {}
    try:
        return json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        return {}


class ToolRunner:
    """
    Runs the tool calls requested by the LLM and adds their results to the context.

    Each call runs the ``before_tool``/``after_tool`` hooks and is traced as an
    ``execute_tool {name}`` span. A tool that requires approval, or that calls
    ``ctx.interrupt()``, interrupts the conversation; when it is resumed, the call
    runs again with the answer.
    """

    def __init__(self, behaviour: Any, context: ContextManager, hooks: List[Any], parallel: bool = True):
        """
        Args:
            behaviour: The behaviour given to the tools in their :class:`ToolContext`.
            context: The context where the results are added.
            hooks: The hooks of the behaviour.
            parallel: Run the calls of one LLM turn concurrently.
        """
        self.behaviour = behaviour
        self.context = context
        self.hooks = hooks
        self.parallel = parallel
        #: The answers of the interrupts being resumed, by tool call id: (kind, answer)
        self.resume_values: Dict[str, Tuple[str, str]] = {}

    @contextmanager
    def resuming(self, tool_call_id: str, kind: str, answer: str) -> Iterator[None]:
        """Run the tool call ``tool_call_id`` again with the answer to its interrupt."""
        self.resume_values[tool_call_id] = (kind, answer)
        try:
            yield
        finally:
            self.resume_values.pop(tool_call_id, None)

    async def run_round(
        self,
        tool_calls: List[Dict[str, Any]],
        tools: List[LLMTool],
        ready_signal_tool: Optional[ReadyForStructuredOutputTool],
        iteration: int,
        ctx: CallbackContext,
    ) -> bool:
        """
        Run the tool calls of one LLM turn and add their results to the context.

        Returns:
            Whether the LLM signalled that it is ready for the structured output.

        Raises:
            ConversationInterrupted: If a tool interrupted the conversation (the results
                of the other calls are in the context already).
            ConversationHandedOff: If a tool transferred the conversation to another agent
                (the results of all the calls are in the context already).
        """
        conversation_id = ctx.conversation_id
        # The ready signal for structured output is always processed last
        ready_call = None
        if ready_signal_tool:
            ready_call = next(
                (tc for tc in tool_calls if tc.get("name") == ReadyForStructuredOutputTool.TOOL_NAME), None
            )
        regular_calls = [tc for tc in tool_calls if tc is not ready_call]

        interrupted = []
        handoff: Optional[Handoff] = None
        for tool_name, tool_id, result in await self.run(regular_calls, tools, iteration, ctx):
            if isinstance(result, ToolInterrupted):
                interrupted.append((tool_name, tool_id, result.interrupt))
                continue
            if isinstance(result, ToolHandedOff):
                if handoff is None:
                    handoff = result.handoff
                    result = f"Conversation transferred to {handoff.to}."
                else:
                    result = {"error": f"The conversation was already transferred to {handoff.to}."}
            self.context.add_tool_result(tool_name, result, tool_id, conversation_id)
        if handoff is not None:
            for tool_name, tool_id, _ in interrupted:
                self.context.add_tool_result(
                    tool_name, {"error": f"The conversation was transferred to {handoff.to}."}, tool_id, conversation_id
                )
            raise ConversationHandedOff(handoff)
        if interrupted:
            raise ConversationInterrupted(*interrupted[0])

        if ready_call is None:
            return False
        logger.info("LLM signaled readiness for structured output, switching to parsing API")
        tool_id = ready_call.get("id") or f"call_{ReadyForStructuredOutputTool.TOOL_NAME}_{iteration}"
        result = await ready_signal_tool.execute(**(ready_call.get("arguments") or {}))
        self.context.add_tool_result(ready_call.get("name"), result, tool_id, conversation_id)
        return True

    def pending_calls(self, conversation_id: str) -> List[Dict[str, Any]]:
        """The tool calls of the last assistant message that have no result yet."""
        answered = set()
        for message in reversed(self.context.get_conversation_history(conversation_id)):
            role = message.get("role")
            if role == "tool":
                answered.add(message.get("tool_call_id"))
                continue
            if role != "assistant" or not message.get("tool_calls"):
                return []
            return [
                {
                    "id": call.get("id"),
                    "name": (call.get("function") or {}).get("name"),
                    "arguments": parse_arguments((call.get("function") or {}).get("arguments")),
                }
                for call in message["tool_calls"]
                if call.get("id") not in answered
            ]
        return []

    async def run(
        self,
        tool_calls: List[Dict[str, Any]],
        tools: List[LLMTool],
        iteration: int,
        ctx: Optional[CallbackContext] = None,
    ) -> List[ToolResult]:
        """
        Execute the tool calls of one LLM turn.

        Returns:
            (tool name, tool call id, result) for each call, in the order of ``tool_calls``.
            A failing or unknown tool gives ``{"error": ...}`` as its result, an
            interrupted one a :class:`ToolInterrupted`, and one that transferred the
            conversation a :class:`~spade_llm.multiagent.handoff.ToolHandedOff`.
        """
        if self.parallel and len(tool_calls) > 1:
            return list(await asyncio.gather(*(self.run_one(tc, tools, iteration, ctx) for tc in tool_calls)))
        return [await self.run_one(tc, tools, iteration, ctx) for tc in tool_calls]

    async def run_one(
        self,
        tool_call: Dict[str, Any],
        tools: List[LLMTool],
        iteration: int,
        ctx: Optional[CallbackContext] = None,
    ) -> ToolResult:
        """Execute one tool call."""
        tool_name = tool_call.get("name")
        tool_args = dict(tool_call.get("arguments") or {})
        tool_id = tool_call.get("id") or f"call_{tool_name}_{iteration}"
        logger.info(f"Processing tool call: {tool_name} with args: {tool_args}")
        conversation_id = ctx.conversation_id if ctx else (get_current_conversation_id() or "")
        publish = getattr(self.behaviour, "publish", None) or no_publish
        publish(
            "llm.tool.call",
            conversation=conversation_id,
            call=tool_id,
            tool=tool_name,
            arguments=preview(tool_args, 2000),
            iteration=iteration,
        )
        start = time.monotonic()

        def finished(status: str, result: Any = None) -> None:
            publish(
                "llm.tool.result",
                conversation=conversation_id,
                call=tool_id,
                tool=tool_name,
                status=status,
                result=preview(result),
                duration_ms=round((time.monotonic() - start) * 1000),
            )

        tool = next((t for t in tools if t.name == tool_name), None)
        if tool is None:
            error_msg = f"Tool {tool_name} not found"
            logger.error(error_msg)
            finished("error", {"error": error_msg})
            return tool_name, tool_id, {"error": error_msg}

        tool_ctx = self._tool_context(ctx, tool_id, tool_name)
        with start_span(
            f"execute_tool {tool_name}",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": tool_name,
                "gen_ai.tool.call.id": tool_id,
                "gen_ai.tool.type": "function",
                "gen_ai.conversation.id": tool_ctx.conversation_id,
            },
        ) as span:
            resume = self.resume_values.pop(tool_id, None)
            status = "hook"
            result = await run_before_hooks(self.hooks, "before_tool", tool_ctx, tool, tool_args)
            if result is None:
                status = "ok"
                try:
                    result = await self.invoke(tool, tool_args, tool_ctx, resume)
                except asyncio.CancelledError:
                    raise
                except Interrupt as interrupt:
                    logger.info(f"Tool {tool_name} interrupted the conversation: {interrupt.question}")
                    finished("interrupted", interrupt.question)
                    return tool_name, tool_id, ToolInterrupted(interrupt)
                except Handoff as handoff:
                    logger.info(f"Tool {tool_name} transferred the conversation to {handoff.to}")
                    finished("handoff", f"Conversation transferred to {handoff.to}")
                    return tool_name, tool_id, ToolHandedOff(handoff)
                except Exception as e:
                    error_msg = f"Error executing tool {tool_name}: {str(e)}"
                    logger.error(error_msg)
                    set_error(span, e)
                    result = {"error": error_msg}
                    status = "error"
            result = await run_after_hooks(self.hooks, "after_tool", tool_ctx, tool, tool_args, result)
        if status == "ok" and isinstance(result, dict) and set(result) == {"error"}:
            status = "error"  # e.g. a call rejected by a human
        finished(status, result)
        return tool_name, tool_id, result

    def _tool_context(self, ctx: Optional[CallbackContext], tool_id: str, tool_name: str) -> ToolContext:
        return ToolContext(
            conversation_id=ctx.conversation_id if ctx else (get_current_conversation_id() or ""),
            message=ctx.message if ctx else None,
            behaviour=self.behaviour,
            state=ctx.state if ctx else {},
            tool_call_id=tool_id,
            tool_name=tool_name,
        )

    async def invoke(
        self,
        tool: LLMTool,
        arguments: Dict[str, Any],
        tool_ctx: ToolContext,
        resume: Optional[Tuple[str, str]] = None,
    ) -> Any:
        """
        Run a tool, asking for approval first if it requires it.

        ``resume`` is ``(kind, answer)`` when the call is resumed after an interrupt.

        Raises:
            Interrupt: If the call needs an answer first (approval or ``ctx.interrupt()``).
        """
        if resume is not None and resume[0] == "approval":
            if not is_approval(resume[1]):
                logger.info(f"Call to {tool.name} rejected: {resume[1]}")
                return {"error": f"The call was rejected by a human. Their answer: {resume[1]}"}
        elif needs_approval(tool, arguments):
            raise Interrupt(
                f"The agent wants to call {tool.name} with {json.dumps(arguments, default=str)}. Do you approve?",
                kind="approval",
            )
        elif resume is not None:
            tool_ctx.resume_value = resume[1]

        if getattr(tool, "accepts_tool_context", False):
            result = await tool.execute(_tool_context=tool_ctx, **arguments)
        else:
            result = await tool.execute(**arguments)
        logger.info(f"Tool {tool.name} executed successfully")
        return result

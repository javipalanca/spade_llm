"""Hooks to observe and change what an LLM agent does.

A hook is an object with any of the methods of :class:`AgentHooks`. They are
called around the processing of a message (``before_agent``/``after_agent``),
each LLM call (``before_model``/``after_model``) and each tool call
(``before_tool``/``after_tool``). The methods can be sync or async.

A ``before_*`` method that returns something other than ``None`` skips the
step and its value is used instead (a reply, an LLM response or a tool
result). An ``after_*`` method that returns something other than ``None``
replaces the result. With several hooks they run in order, and the first
``before_*`` returning a value wins.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from spade.agent import Agent
    from spade.message import Message

    from .context import ContextManager
    from .tools import LLMTool

logger = logging.getLogger("spade_llm.hooks")


@dataclass
class CallbackContext:
    """
    What a hook or a tool knows about the message being processed.

    Attributes:
        conversation_id: The conversation of the message.
        message: The message being answered (``None`` when not available).
        behaviour: The ``LLMBehaviour`` processing it.
        state: Per-conversation state. Hooks and tools can keep data in it; it is
            saved with the conversation when the agent has a conversation store.
    """

    conversation_id: str
    message: Optional["Message"] = None
    behaviour: Any = None
    state: Dict[str, Any] = field(default_factory=dict)

    @property
    def agent(self) -> Optional["Agent"]:
        """The agent running the behaviour."""
        return getattr(self.behaviour, "agent", None)

    @property
    def context(self) -> Optional["ContextManager"]:
        """The context manager of the behaviour."""
        return getattr(self.behaviour, "context", None)

    @property
    def history(self) -> List[Dict[str, Any]]:
        """The messages of the conversation so far."""
        context = self.context
        return context.get_conversation_history(self.conversation_id) if context else []


@dataclass
class ModelRequest:
    """
    An LLM call about to be made. ``before_model`` hooks can change it.

    Attributes:
        tools: Tools offered to the LLM in this call.
        output_schema: Pydantic model for structured output, if any.
        iteration: Number of the LLM call for the current message (1 for the first).
    """

    tools: List["LLMTool"]
    output_schema: Optional[Any] = None
    iteration: int = 1


class AgentHooks:
    """
    Base class for hooks. Override the methods you need; each can be sync or async.

    Example:
        ```python
        class LogTools(AgentHooks):
            async def before_tool(self, ctx, tool, args):
                print(f"{ctx.conversation_id}: {tool.name}({args})")

        agent = LLMAgent(..., hooks=[LogTools()])
        ```
    """

    def before_agent(self, ctx: CallbackContext) -> Optional[str]:
        """Called before a message is processed. Return a string to reply with it (no LLM call)."""
        return None

    def after_agent(self, ctx: CallbackContext, response: str) -> Optional[str]:
        """Called with the final response before it is sent. Return a string to replace it."""
        return None

    def before_model(self, ctx: CallbackContext, request: ModelRequest) -> Optional[Dict[str, Any]]:
        """
        Called before each LLM call. ``request`` can be changed in place.

        Return an LLM response (a dict with ``text``, ``tool_calls`` and ``structured``,
        as returned by the provider) to skip the call, e.g. for caching or mocking.
        """
        return None

    def after_model(self, ctx: CallbackContext, response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Called with each LLM response. Return a response to replace it."""
        return None

    def before_tool(self, ctx: CallbackContext, tool: "LLMTool", args: Dict[str, Any]) -> Optional[Any]:
        """Called before each tool call. ``args`` can be changed in place. Return a value to skip the call."""
        return None

    def after_tool(self, ctx: CallbackContext, tool: "LLMTool", args: Dict[str, Any], result: Any) -> Optional[Any]:
        """Called with each tool result (``{"error": ...}`` if it failed). Return a value to replace it."""
        return None


HOOK_METHODS = ("before_agent", "after_agent", "before_model", "after_model", "before_tool", "after_tool")


async def _call(hook: Any, method: str, *args: Any) -> Optional[Any]:
    func = getattr(hook, method, None)
    if func is None:
        return None
    result = func(*args)
    if inspect.isawaitable(result):
        result = await result
    if result is not None:
        logger.debug("Hook %s.%s returned a value", type(hook).__name__, method)
    return result


async def run_before_hooks(hooks: Sequence[Any], method: str, *args: Any) -> Optional[Any]:
    """
    Call ``method`` on each hook that defines it, in order.

    Returns the first value that is not ``None`` (the following hooks are not called).
    """
    for hook in hooks:
        result = await _call(hook, method, *args)
        if result is not None:
            return result
    return None


async def run_after_hooks(hooks: Sequence[Any], method: str, *args: Any) -> Any:
    """
    Call ``method`` on each hook that defines it, in order, passing the current result last.

    ``args`` ends with the initial result. A hook returning a value replaces the
    result for the following hooks. Returns the final result.
    """
    *fixed, result = args
    for hook in hooks:
        new = await _call(hook, method, *fixed, result)
        if new is not None:
            result = new
    return result

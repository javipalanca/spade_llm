"""
The LLM inspector of the web interface of an agent: its page (``/spade/ext/llm/``)
and its JSON API (``/spade/api/llm``). It needs SPADE 4.3 or later (with
``agent.events`` and web extensions); with older versions nothing is added.

It shows every :class:`~spade_llm.behaviour.LLMBehaviour` of the agent: its model,
tools, guardrails and hooks, its conversations (the messages, LLM calls, tool calls
and interrupts of each one, from the ``llm.*`` events), the tokens and cost, and
the questions waiting for an answer, which can be answered from the page.

:class:`~spade_llm.agent.LLMAgent` adds it by itself. For an agent with an
``LLMBehaviour`` it is added when the behaviour starts (before the web server).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

from aiohttp import web as aioweb

from .events import preview

try:  # SPADE 4.3 or later
    from spade.web.api import action, json_body, json_error, json_response, require_alive
    from spade.web.extensions import WebExtension
except ImportError:  # pragma: no cover - an older SPADE: no LLM inspector
    WebExtension = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:  # pragma: no cover
    from .behaviour import LLMBehaviour

logger = logging.getLogger("spade_llm.web")

STATIC_PATH = Path(__file__).resolve().parent / "static"

#: The name of the extension (its page is ``/spade/ext/llm/``)
NAME = "llm"


def llm_behaviours(agent: Any) -> List["LLMBehaviour"]:
    """The LLM behaviours of an agent, in the order they were added."""
    from .behaviour import LLMBehaviour

    return [b for b in getattr(agent, "behaviours", []) if isinstance(b, LLMBehaviour)]


def install(agent: Any) -> bool:
    """
    Add the LLM inspector to the web interface of ``agent`` (once).

    Returns:
        Whether the inspector is in the web interface (it is not with a SPADE without
        web extensions, or when the web server started before).
    """
    dashboard = getattr(getattr(agent, "web", None), "dashboard", None)
    extensions = getattr(dashboard, "extensions", None)
    if WebExtension is None or extensions is None:
        return False
    if NAME in extensions:
        return True
    try:
        agent.web.add_extension(LLMWebExtension())
    except RuntimeError as error:  # the web server already started
        logger.info("The LLM inspector is not in the web interface: %s", error)
        return False
    return True


def _action(controller: Any) -> Any:
    """``spade.web.api.action`` (only JSON requests from pages of the same site)."""
    return action(controller) if WebExtension is not None else controller


# The state of the behaviours, for the API


def _describe(obj: Any) -> str:
    return getattr(obj, "name", None) or type(obj).__name__


def provider_info(provider: Any) -> Dict[str, Any]:
    """What is known of the LLM provider (never its keys)."""
    return {
        "class": type(provider).__name__,
        "model": getattr(provider, "model", None),
        "temperature": getattr(provider, "temperature", None),
        "max_tokens": getattr(provider, "max_tokens", None),
        "base_url": getattr(provider, "base_url", None),
    }


def tool_info(tool: Any) -> Dict[str, Any]:
    approval = getattr(tool, "requires_approval", False)
    return {
        "name": tool.name,
        "description": getattr(tool, "description", "") or "",
        "parameters": getattr(tool, "parameters", None) or {},
        "approval": "sometimes" if callable(approval) else bool(approval),
        "class": type(tool).__name__,
    }


def interrupt_info(pending: Any) -> Dict[str, Any]:
    return {
        "id": pending.interrupt_id,
        "conversation": pending.conversation_id,
        "tool": pending.tool_name,
        "call": pending.tool_call_id,
        "question": pending.question,
        "context": pending.context,
        "to": pending.to,
        "type": pending.kind,
    }


def conversation_summary(behaviour: "LLMBehaviour", index: int, conversation_id: str) -> Dict[str, Any]:
    record = behaviour.conversations.states.get(conversation_id) or {}
    pending = behaviour.interrupts.of_conversation(conversation_id)
    history = behaviour.context.get_conversation_history(conversation_id)
    last_user = next((m for m in reversed(history) if m.get("role") == "user"), None)
    return {
        "id": conversation_id,
        "behaviour": index,
        "state": str(record.get("state", "unknown")),
        "interactions": record.get("interaction_count", 0),
        "start": record.get("start_time"),
        "last_activity": record.get("last_activity"),
        "messages": len(history),
        "last_message": preview(last_user.get("content"), 160) if last_user else None,
        "usage": behaviour.conversations.get_usage(conversation_id).to_dict(),
        "interrupt": pending.interrupt_id if pending else None,
        "handed_off_to": record.get("handed_off_to"),
    }


def behaviour_info(behaviour: "LLMBehaviour", index: int) -> Dict[str, Any]:
    tools = behaviour.get_tools()
    return {
        "index": index,
        "id": getattr(behaviour, "id", None),
        "name": str(behaviour),
        "class": type(behaviour).__name__,
        "provider": provider_info(behaviour.model.provider),
        "system_prompt": getattr(behaviour.context, "_system_prompt", None),
        "tools": [tool_info(t) for t in tools],
        "guardrails": {
            "input": [_describe(g) for g in behaviour.input_guardrails],
            "output": [_describe(g) for g in behaviour.output_guardrails],
        },
        "hooks": [type(h).__name__ for h in behaviour.hooks],
        "settings": {
            "reply_to": behaviour.reply_to,
            "routing": behaviour.routing_function is not None,
            "structured_output": getattr(behaviour.output_schema, "__name__", None),
            "stream": bool(behaviour.stream),
            "max_tool_iterations": behaviour.max_tool_iterations,
            "max_interactions": behaviour.max_interactions_per_conversation,
            "soft_timeout": behaviour.soft_timeout,
            "hard_timeout": behaviour.hard_timeout,
            "concurrent_conversations": behaviour.concurrent_conversations,
            "parallel_tool_calls": behaviour.tool_runner.parallel,
            "memory": behaviour.interaction_memory is not None,
            "store": type(behaviour.conversations.store).__name__ if behaviour.conversations.store else None,
            "trace": behaviour.trace,
        },
        "usage": behaviour.get_usage().to_dict(),
        "conversations": sorted(
            (conversation_summary(behaviour, index, cid) for cid in list(behaviour.conversations.states)),
            key=lambda c: c["last_activity"] or 0,
            reverse=True,
        ),
        "interrupts": [interrupt_info(p) for p in behaviour.get_pending_interrupts()],
    }


def llm_info(agent: Any) -> Dict[str, Any]:
    """The state of the LLM behaviours of an agent."""
    counts = getattr(getattr(agent, "events", None), "counts", {}) or {}
    return {
        "behaviours": [behaviour_info(b, i) for i, b in enumerate(llm_behaviours(agent))],
        "counts": {k: v for k, v in counts.items() if k.startswith("llm.")},
    }


def history_info(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The messages of a conversation (as the LLM sees them), for the API."""
    shown = []
    for message in messages:
        entry: Dict[str, Any] = {"role": message.get("role"), "content": preview(message.get("content"), 20000)}
        for key in ("name", "tool_call_id"):
            if message.get(key):
                entry[key] = message[key]
        calls = message.get("tool_calls")
        if calls:
            entry["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "name": (call.get("function") or {}).get("name") or call.get("name"),
                    "arguments": preview((call.get("function") or {}).get("arguments") or call.get("arguments"), 4000),
                }
                for call in calls
            ]
        shown.append(entry)
    return shown


class LLMWebExtension(WebExtension or object):  # type: ignore[misc]
    """The LLM inspector: model, tools, conversations, LLM and tool calls, tokens and interrupts."""

    def __init__(self) -> None:
        from . import __version__

        super().__init__(NAME, "LLM", icon="sparkles", static_path=STATIC_PATH, module="llm.js", version=__version__)

    def routes(self, router: aioweb.UrlDispatcher) -> None:
        router.add_get("/spade/api/llm", self.get_state)
        router.add_get("/spade/api/llm/conversations/{conversation}", self.get_conversation)
        router.add_post("/spade/api/llm/conversations/{conversation}/reset", self.reset)
        router.add_post("/spade/api/llm/interrupts/{interrupt}", self.answer)

    def _find_conversation(self, conversation_id: str) -> tuple:
        for index, behaviour in enumerate(llm_behaviours(self.agent)):
            if conversation_id in behaviour.conversations.states or behaviour.context.has_conversation(conversation_id):
                return index, behaviour
        raise json_error(aioweb.HTTPNotFound, f"No conversation {conversation_id}")

    async def get_state(self, request: aioweb.Request) -> aioweb.Response:
        return json_response(llm_info(self.agent))

    async def get_conversation(self, request: aioweb.Request) -> aioweb.Response:
        conversation_id = request.match_info["conversation"]
        index, behaviour = self._find_conversation(conversation_id)
        pending = behaviour.interrupts.of_conversation(conversation_id)
        data = behaviour.conversations.data.get(conversation_id) or {}
        return json_response(
            {
                **conversation_summary(behaviour, index, conversation_id),
                "history": history_info(behaviour.context.get_conversation_history(conversation_id)),
                "context": behaviour.context.get_context_stats(conversation_id),
                "data": {str(k): preview(v, 500) for k, v in data.items()},
                "pending": interrupt_info(pending) if pending else None,
            }
        )

    @_action
    async def reset(self, request: aioweb.Request) -> aioweb.Response:
        require_alive(self.agent)
        conversation_id = request.match_info["conversation"]
        _, behaviour = self._find_conversation(conversation_id)
        if behaviour.interrupts.of_conversation(conversation_id):
            raise json_error(aioweb.HTTPConflict, "The conversation is waiting for the answer to a question")
        behaviour.reset_conversation(conversation_id)
        return json_response({"conversation": conversation_id})

    @_action
    async def answer(self, request: aioweb.Request) -> aioweb.Response:
        require_alive(self.agent)
        interrupt_id = request.match_info["interrupt"]
        data = await json_body(request)
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise json_error(aioweb.HTTPBadRequest, "Write the answer")
        for behaviour in llm_behaviours(self.agent):
            if await behaviour.answer_interrupt(interrupt_id, answer.strip(), via="web"):
                return json_response({"interrupt": interrupt_id})
        raise json_error(aioweb.HTTPNotFound, f"No question {interrupt_id} waiting for an answer")

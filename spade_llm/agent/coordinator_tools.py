"""The tools a CoordinatorAgent gives its LLM to delegate tasks to its subagents."""

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..tools.llm_tool import LLMTool

if TYPE_CHECKING:  # pragma: no cover
    from .coordinator_agent import CoordinatorAgent

logger = logging.getLogger("spade_llm.agent.coordinator")


def coordination_tools(coordinator: "CoordinatorAgent") -> List[LLMTool]:
    """All the coordination tools of a coordinator."""
    return [
        CoordinatorTool(
            "send_to_agent",
            "Delegate a task to one subagent and wait for its response. Use it for sequential work, "
            "when you need the result before going on.",
            {
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string", "description": "The JID of the subagent"},
                    "message": {
                        "type": "string",
                        "description": "The task for the subagent, with all the information it needs",
                    },
                },
                "required": ["agent_id", "message"],
            },
            coordinator,
            send_to_agent,
        ),
        CoordinatorTool(
            "send_to_agents_parallel",
            "Delegate tasks to several subagents at once and wait for all the responses. Use it when "
            "the tasks are independent.",
            {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent_id": {"type": "string", "description": "The JID of the subagent"},
                                "message": {"type": "string", "description": "The task for the subagent"},
                            },
                            "required": ["agent_id", "message"],
                        },
                        "description": "The tasks, each with agent_id and message",
                    }
                },
                "required": ["tasks"],
            },
            coordinator,
            send_to_agents_parallel,
        ),
        CoordinatorTool(
            "list_subagents",
            "List the subagents, what they do and their status (idle, working, timeout).",
            {"type": "object", "properties": {}, "required": []},
            coordinator,
            list_subagents,
        ),
        CoordinatorTool(
            "complete_task",
            "Signal that the coordination is finished (optional: your next answer goes to the user anyway).",
            {"type": "object", "properties": {}, "required": []},
            coordinator,
            complete_task,
        ),
    ]


class CoordinatorTool(LLMTool):
    """A coordination tool: its function gets the coordinator and the context of the call."""

    accepts_tool_context = True

    def __init__(self, name: str, description: str, parameters: Dict[str, Any], coordinator, func):
        self.coordinator = coordinator
        self._coordination_func = func

        async def call(_tool_context: Any = None, **arguments: Any) -> str:
            return await func(coordinator, _tool_context, **arguments)

        super().__init__(name=name, description=description, parameters=parameters, func=call)


def _conversation_of(tool_context: Any) -> Optional[str]:
    return getattr(tool_context, "conversation_id", None) or None


async def _delegate(coordinator: "CoordinatorAgent", agent_id: str, message: str, tool_context: Any) -> str:
    """Send a task to a subagent and wait for its reply (the text for the LLM)."""
    reply = await coordinator.delegate(agent_id, message, conversation_id=_conversation_of(tool_context))
    if reply is None:
        return f"Error: {agent_id} did not respond within {coordinator.subagent_response_timeout} seconds"
    return reply


async def send_to_agent(coordinator: "CoordinatorAgent", tool_context: Any, agent_id: str, message: str) -> str:
    known = await coordinator.resolve_subagent(agent_id)
    if known is None:
        return f"Error: {agent_id} is not a subagent of this coordinator"
    return f"Response from {known}: {await _delegate(coordinator, known, message, tool_context)}"


async def send_to_agents_parallel(
    coordinator: "CoordinatorAgent", tool_context: Any, tasks: List[Dict[str, str]]
) -> str:
    resolved = [(await coordinator.resolve_subagent(task.get("agent_id", "")), task) for task in tasks]
    invalid = [task.get("agent_id", "") for known, task in resolved if known is None]
    if invalid:
        return f"Error: {', '.join(invalid)} are not subagents of this coordinator"

    logger.info(f"Sending {len(tasks)} tasks in parallel")
    replies = await asyncio.gather(
        *(_delegate(coordinator, known, task.get("message", ""), tool_context) for known, task in resolved)
    )
    # The replies in the order of the tasks
    return "\n\n".join(f"Response from {known}: {reply}" for (known, _), reply in zip(resolved, replies))


async def list_subagents(coordinator: "CoordinatorAgent", tool_context: Any) -> str:
    lines = []
    for agent_id, card in (await coordinator.subagents()).items():
        status = coordinator.agent_status.get(agent_id, "idle")
        about = f" - {card.description}" if card is not None and card.description else ""
        lines.append(f"- {agent_id} ({status}){about}")
    if not lines:
        return "There are no subagents."
    return "Subagents:\n" + "\n".join(lines)


async def complete_task(coordinator: "CoordinatorAgent", tool_context: Any) -> str:
    coordinator.mark_task_completed()
    return "Task completed."

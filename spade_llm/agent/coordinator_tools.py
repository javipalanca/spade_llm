"""The tools a CoordinatorAgent gives its LLM to delegate tasks to its subagents."""

import asyncio
import logging
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional

from spade.message import Message

from ..tools.llm_tool import LLMTool
from ..tracing import inject_trace_context

if TYPE_CHECKING:  # pragma: no cover
    from .coordinator_agent import CoordinatorAgent

logger = logging.getLogger("spade_llm.agent.coordinator")


def coordination_tools(coordinator: "CoordinatorAgent") -> List[LLMTool]:
    """All the coordination tools of a coordinator."""
    return [
        send_to_agent_tool(coordinator),
        send_to_agents_parallel_tool(coordinator),
        list_subagents_tool(coordinator),
        complete_task_tool(coordinator),
    ]


async def send_task(coordinator: "CoordinatorAgent", agent_id: str, body: str) -> None:
    """Send a task to a subagent, in the shared coordination conversation."""
    msg = Message(to=agent_id)
    msg.set_metadata("message_type", "llm")
    msg.set_metadata("coordination_session", coordinator.coordination_session)
    msg.thread = coordinator.coordination_session  # Force shared context
    msg.body = body
    inject_trace_context(msg)

    await coordinator.llm_behaviour.send(msg)
    coordinator.agent_status[agent_id] = "working"


async def wait_for_replies(coordinator: "CoordinatorAgent", agent_ids: Iterable[str]) -> Dict[str, Optional[str]]:
    """
    Wait for the replies of some subagents, up to ``subagent_response_timeout`` seconds.

    The replies are taken directly from the mailbox of the coordinator (before its
    LLMBehaviour gets them) while the LLM turn runs, and added to the coordination
    context. Other messages that arrive meanwhile are added to the context too.

    Returns:
        The text of the reply of each subagent, or ``None`` if it did not reply in time.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + coordinator.subagent_response_timeout
    pending = set(agent_ids)
    replies: Dict[str, Optional[str]] = {}

    while pending:
        if loop.time() > deadline:
            for agent_id in pending:
                logger.warning(
                    f"Timeout waiting for response from {agent_id} (>{coordinator.subagent_response_timeout}s)"
                )
                coordinator.agent_status[agent_id] = "timeout"
                replies[agent_id] = None
            break

        msg = await coordinator.llm_behaviour.receive(timeout=0.1)
        if msg:
            sender = str(msg.sender)
            if sender in pending:
                pending.discard(sender)
                coordinator.agent_status[sender] = "idle"
                replies[sender] = msg.body
                logger.info(f"Received response from {sender} ({len(pending)} remaining): {msg.body[:100]}...")
                coordinator.context.add_message(msg, coordinator.coordination_session)
            else:
                # Not a reply we are waiting for: it cannot be put back, so it goes to the context
                logger.debug(f"Received message from {sender} while waiting for subagents, adding to context")
                coordinator.context.add_message(msg, msg.thread or coordinator.coordination_session)

        await asyncio.sleep(0.05)

    return replies


def send_to_agent_tool(coordinator: "CoordinatorAgent") -> LLMTool:
    """Delegate a task to one subagent and wait for its reply (sequential workflows)."""

    async def send_to_agent(agent_id: str, message: str) -> str:
        if agent_id not in coordinator.subagent_ids:
            return f"Error: {agent_id} is not a registered subagent"

        logger.info(f"Sending task to {agent_id} and waiting for response...")
        await send_task(coordinator, agent_id, message)
        reply = (await wait_for_replies(coordinator, [agent_id]))[agent_id]
        if reply is None:
            return f"Error: {agent_id} did not respond within {coordinator.subagent_response_timeout} seconds"
        return f"Response from {agent_id}: {reply}"

    return LLMTool(
        name="send_to_agent",
        description="Delegate a task to a specific subagent and wait for their response. Use for sequential workflows where you need the result before proceeding.",
        parameters={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The JID of the target subagent"},
                "message": {
                    "type": "string",
                    "description": "The task, question, or request to send to the subagent",
                },
            },
            "required": ["agent_id", "message"],
        },
        func=send_to_agent,
    )


def send_to_agents_parallel_tool(coordinator: "CoordinatorAgent") -> LLMTool:
    """Delegate tasks to several subagents at once and wait for all the replies."""

    async def send_to_agents_parallel(tasks: List[Dict[str, str]]) -> str:
        invalid_agents = [task["agent_id"] for task in tasks if task["agent_id"] not in coordinator.subagent_ids]
        if invalid_agents:
            return f"Error: {', '.join(invalid_agents)} are not registered subagents"

        logger.info(f"Sending parallel tasks to {len(tasks)} agents...")
        for task in tasks:
            await send_task(coordinator, task["agent_id"], task["message"])
        replies = await wait_for_replies(coordinator, [task["agent_id"] for task in tasks])

        timeout_error = f"Error: did not respond within {coordinator.subagent_response_timeout} seconds"

        def reply_of(agent_id: str) -> str:
            reply = replies.get(agent_id)
            return timeout_error if reply is None else reply

        # The replies in the order of the tasks
        return "\n\n".join(f"Response from {task['agent_id']}: {reply_of(task['agent_id'])}" for task in tasks)

    return LLMTool(
        name="send_to_agents_parallel",
        description="Delegate tasks to multiple subagents in parallel and wait for all responses. Use when tasks are independent and can run concurrently for faster execution.",
        parameters={
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent_id": {"type": "string", "description": "The JID of the target subagent"},
                            "message": {"type": "string", "description": "The task, question, or request to send"},
                        },
                        "required": ["agent_id", "message"],
                    },
                    "description": "List of tasks to delegate in parallel, each with agent_id and message",
                }
            },
            "required": ["tasks"],
        },
        func=send_to_agents_parallel,
    )


def list_subagents_tool(coordinator: "CoordinatorAgent") -> LLMTool:
    """List the subagents and their status."""

    def list_subagents() -> str:
        agent_info = [
            f"- {agent_id}: {coordinator.agent_status.get(agent_id, 'idle')}" for agent_id in coordinator.subagent_ids
        ]
        return f"Subagents in coordination session '{coordinator.coordination_session}':\n" + "\n".join(agent_info)

    return LLMTool(
        name="list_subagents",
        description="List all registered subagents and their current status (idle, working, timeout)",
        parameters={"type": "object", "properties": {}, "required": []},
        func=list_subagents,
    )


def complete_task_tool(coordinator: "CoordinatorAgent") -> LLMTool:
    """Signal that the coordination is complete: the answer goes back to the original requester."""

    def complete_task() -> str:
        coordinator.mark_task_completed()
        logger.info("Task completed.")
        return "Task completed."

    return LLMTool(
        name="complete_task",
        description="Signal that all coordination work is finished. Call this with your final summary to send the result back to the original requester.",
        parameters={"type": "object", "properties": {}, "required": []},
        func=complete_task,
    )

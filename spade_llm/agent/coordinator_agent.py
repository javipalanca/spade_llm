"""
CoordinatorAgent: Specialized agent for multi-agent coordination

This module provides a CoordinatorAgent class that extends LLMAgent
to coordinate multiple subordinate agents.

Architecture:
- Coordinator uses CoordinationContextManager to see ALL coordination messages
- Subagents are regular LLMAgent instances that only see their individual tasks
- Coordinator routes work sequentially and waits for responses before proceeding
- All coordination happens in a shared session ID for the coordinator's visibility
"""

import logging
from typing import Any, Dict, List, Optional, Set, Union

from spade.message import Message

from spade_llm.agent.coordinator_tools import coordination_tools
from spade_llm.agent.llm_agent import LLMAgent
from spade_llm.context._types import _sanitize_jid_for_name
from spade_llm.context.context_manager import ContextManager
from spade_llm.routing.types import RoutingFunction, RoutingResponse
from spade_llm.utils import generate_conversation_id, generate_unique_id

logger = logging.getLogger("spade_llm.agent.coordinator")


class CoordinationContextManager(ContextManager):
    """
    Context manager specialized for coordination scenarios.

    Forces all subagent conversations to use the same coordination session ID,
    enabling shared context across multiple agent interactions.
    """

    def __init__(self, coordination_session: str, subagent_ids: Set[str], **kwargs):
        super().__init__(**kwargs)
        self.coordination_session = coordination_session
        self._sanitize_jid_for_name = _sanitize_jid_for_name
        self.subagent_ids = subagent_ids

    def _get_coordination_conversation_id(self, msg: Message) -> str:
        """
        Override conversation ID logic for coordination.

        For messages involving subagents, use coordination session ID.
        For external messages, use standard logic.
        """
        sender_str = str(msg.sender)
        to_str = str(msg.to) if hasattr(msg, "to") else ""

        # Check if subagent
        if sender_str in self.subagent_ids or to_str in self.subagent_ids or msg.thread == self.coordination_session:
            return self.coordination_session

        # External conversation
        return generate_conversation_id(msg)

    def add_message(self, message: Message, conversation_id: Optional[str] = None) -> None:
        """Override to use coordination conversation ID logic"""
        if conversation_id is None:
            conversation_id = self._get_coordination_conversation_id(message)

        super().add_message(message, conversation_id)


class CoordinatorAgent(LLMAgent):
    """
    Agent specialized for coordinating multiple subordinate agents.

    Features:
    - Shared conversation context across all subagents
    - Automatic routing of subagent responses back to coordinator
    - Built-in coordination tools
    - Agent registry and status tracking
    """

    def __init__(
        self,
        jid: str,
        password: str,
        subagent_ids: List[str],
        coordination_session: Optional[str] = None,
        routing_function: Optional[RoutingFunction] = None,
        subagent_response_timeout: float = 120.0,
        **kwargs,
    ):
        """
        Initialize the CoordinatorAgent.

        Args:
            jid: The JID for this agent
            password: The password for this agent
            subagent_ids: List of subagent JIDs to coordinate
            coordination_session: Session ID for coordination context
            routing_function: Optional custom routing function
            subagent_response_timeout: Timeout in seconds for waiting for each subagent response
            **kwargs: Additional arguments passed to LLMAgent
        """
        # Validate inputs
        if not subagent_ids:
            raise ValueError("subagent_ids cannot be empty")

        self.subagent_ids = set(subagent_ids)
        self.coordination_session = coordination_session or generate_unique_id("coordination")
        self.subagent_response_timeout = subagent_response_timeout
        self._task_completed = False  # Flag set by complete_task tool

        if routing_function is None:
            routing_function = self._create_coordination_routing()

        if "system_prompt" not in kwargs:
            kwargs["system_prompt"] = self._default_coordination_prompt()

        coordination_context = CoordinationContextManager(
            coordination_session=self.coordination_session,
            subagent_ids=self.subagent_ids,
            system_prompt=kwargs.get("system_prompt"),
            context_management=kwargs.get("context_management", None),
        )

        kwargs["_context_override"] = coordination_context

        # The coordination tools read the subagents' replies from the mailbox while the
        # LLM turn runs, and the coordination state is shared: the coordinator processes
        # one message and one tool call at a time.
        kwargs["concurrent_conversations"] = False
        kwargs["parallel_tool_calls"] = False

        # Initialize tracking before calling super().__init__
        self.agent_status: Dict[str, str] = {agent_id: "idle" for agent_id in self.subagent_ids}
        self._original_requester: Optional[str] = None

        # Call parent init
        super().__init__(jid=jid, password=password, routing_function=routing_function, **kwargs)

    def _default_coordination_prompt(self) -> str:
        """Default system prompt for coordination"""
        agent_list = ", ".join(self.subagent_ids)

        return f"""You are a coordinator agent managing the following subagents: {agent_list}

COORDINATION RULES:
1. Choose the right execution strategy:
   - SEQUENTIAL: When one agent's output is needed as input for another
   - PARALLEL: When tasks are independent and can run concurrently
2. Review the full conversation context to see all agent responses
3. Only YOU can see the full coordination context - subagents only see their individual tasks
4. CRITICAL: When delegating to subagents, include ALL necessary context in your message
5. After receiving responses from all required agents, provide a final summary to the user
6. To signal completion: Call the complete_task tool

Available tools:
- send_to_agent: Delegate a task to ONE subagent and wait for response (SEQUENTIAL)
- send_to_agents_parallel: Delegate tasks to MULTIPLE subagents at once (PARALLEL)
- list_subagents: See available agents and their current status
- complete_task: Signal that coordination is complete

WORKFLOW EXAMPLES:

Sequential (dependency between agents):
1. Ask agent_A to "Calculate X"
2. Wait for result (e.g., "42")
3. Ask agent_B to "Format the number 42" (include the actual value!)

Parallel (independent tasks):
1. Use send_to_agents_parallel to delegate to multiple agents at once
2. All agents work concurrently
3. Collect and combine all responses
"""

    def _create_coordination_routing(self) -> RoutingFunction:
        """Create routing function for coordination responses"""

        def coordination_routing(msg: Message, response: str, context: Dict[str, Any]) -> Union[str, RoutingResponse]:

            sender_str = str(msg.sender)

            if sender_str not in self.subagent_ids and self._original_requester is None:
                self._original_requester = sender_str

            # Check for completion via complete_task tool
            if self._task_completed and self._original_requester is not None:
                # Store the requester to return, then reset for next coordination cycle
                original = self._original_requester
                self._task_completed = False
                self._original_requester = None
                return original

            if sender_str in self.subagent_ids:
                return str(self.jid)

            # External messages: route back to sender
            return str(msg.sender)

        return coordination_routing

    async def setup(self):
        """Override setup to add coordination tools"""
        await super().setup()

        for tool in coordination_tools(self):
            self.add_tool(tool)

    def mark_task_completed(self) -> None:
        """The coordination is complete: the next answer goes back to the original requester."""
        self._task_completed = True

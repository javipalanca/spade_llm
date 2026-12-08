"""
CoordinatorAgent: an agent that delegates the parts of a task to its subagents.

The coordinator is an :class:`LLMAgent` with tools to send tasks to its subagents
(one or several at once) and get their answers. Each conversation of the coordinator
is a coordination of its own: the requests to a subagent in a conversation share a
thread, so the subagent keeps the context of what it was asked in that conversation,
and several conversations can be coordinated at the same time. The answers of the
subagents are received without polling (see :meth:`LLMBehaviour.ask_agent`).
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Set

from spade.message import Message

from spade_llm.agent.coordinator_tools import coordination_tools
from spade_llm.agent.llm_agent import LLMAgent
from spade_llm.context._types import _sanitize_jid_for_name
from spade_llm.context.context_manager import ContextManager
from spade_llm.multiagent.directory import AgentCard
from spade_llm.multiagent.requests import DEFAULT_REQUEST_TIMEOUT, bare_jid
from spade_llm.routing.types import RoutingFunction
from spade_llm.utils import generate_conversation_id

logger = logging.getLogger("spade_llm.agent.coordinator")


class CoordinationContextManager(ContextManager):
    """
    Context manager that puts the messages of some subagents in one shared conversation.

    Deprecated: the :class:`CoordinatorAgent` does not use it any more (each
    conversation of the coordinator is a coordination of its own).
    """

    def __init__(self, coordination_session: str, subagent_ids: Set[str], **kwargs):
        warnings.warn(
            "CoordinationContextManager is deprecated: CoordinatorAgent keeps one coordination per conversation",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(**kwargs)
        self.coordination_session = coordination_session
        self._sanitize_jid_for_name = _sanitize_jid_for_name
        self.subagent_ids = subagent_ids

    def _get_coordination_conversation_id(self, msg: Message) -> str:
        """The shared conversation for the messages of the subagents; the usual one for others."""
        sender_str = str(msg.sender)
        to_str = str(msg.to) if hasattr(msg, "to") else ""
        if sender_str in self.subagent_ids or to_str in self.subagent_ids or msg.thread == self.coordination_session:
            return self.coordination_session
        return generate_conversation_id(msg)

    def add_message(self, message: Message, conversation_id: Optional[str] = None) -> None:
        if conversation_id is None:
            conversation_id = self._get_coordination_conversation_id(message)
        super().add_message(message, conversation_id)


class CoordinatorAgent(LLMAgent):
    """
    An agent that coordinates subagents: its LLM delegates tasks to them and combines
    their answers into the answer for the user.

    Tools of the LLM:

    - ``send_to_agent``: send a task to one subagent and wait for its answer
    - ``send_to_agents_parallel``: send tasks to several subagents at once
    - ``list_subagents``: the subagents, what they do and their status
    - ``complete_task``: optional; the answer of the coordinator goes to the user anyway

    The subagents can be any agents that answer in the thread of the message (an
    ``LLMAgent`` does). With ``discover_subagents=True`` the agents of the directory
    of agents (see :class:`~spade_llm.multiagent.AgentDirectory`) are subagents too.

    Example:
        ```python
        coordinator = CoordinatorAgent(
            "coordinator@localhost", "pwd", provider=provider,
            subagent_ids=["researcher@localhost", "writer@localhost"],
        )
        ```
    """

    def __init__(
        self,
        jid: str,
        password: str,
        subagent_ids: Optional[List[str]] = None,
        coordination_session: Optional[str] = None,
        routing_function: Optional[RoutingFunction] = None,
        subagent_response_timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        discover_subagents: bool = False,
        **kwargs: Any,
    ):
        """
        Args:
            jid: The JID of the coordinator.
            password: Its password.
            subagent_ids: The JIDs of the subagents.
            coordination_session: Deprecated and ignored: each conversation of the
                coordinator is a coordination of its own.
            routing_function: Where the answers of the coordinator go (by default, to
                whoever sent the task).
            subagent_response_timeout: Seconds to wait for the answer of a subagent
                (``None`` waits forever).
            discover_subagents: The agents of the directory of agents are subagents too.
            **kwargs: Other arguments of :class:`LLMAgent` (``provider``, ``system_prompt``...).
        """
        if not subagent_ids and not discover_subagents:
            raise ValueError("subagent_ids cannot be empty (unless discover_subagents=True)")
        if coordination_session is not None:
            warnings.warn(
                "coordination_session is deprecated and ignored: "
                "each conversation of the CoordinatorAgent is a coordination of its own",
                DeprecationWarning,
                stacklevel=2,
            )
        kwargs.pop("_context_override", None)

        self.subagent_ids: Set[str] = {str(agent_id) for agent_id in subagent_ids or []}
        self.subagent_response_timeout = subagent_response_timeout
        self.discover_subagents = discover_subagents
        #: The status of each subagent: idle, working or timeout
        self.agent_status: Dict[str, str] = {agent_id: "idle" for agent_id in self.subagent_ids}
        self._working: Dict[str, int] = {}

        if "system_prompt" not in kwargs:
            kwargs["system_prompt"] = self._default_coordination_prompt()
        super().__init__(jid=jid, password=password, routing_function=routing_function, **kwargs)

    def _default_coordination_prompt(self) -> str:
        """The default system prompt of a coordinator."""
        if self.subagent_ids:
            agents = f"You coordinate these subagents: {', '.join(sorted(self.subagent_ids))}."
        else:
            agents = "You coordinate the agents of the directory (use list_subagents to see them)."
        return f"""{agents}

How to work:
1. Split the task of the user into the parts each subagent can do.
2. Choose how to run them:
   - SEQUENTIAL (send_to_agent): when the result of one subagent is needed by another one.
   - PARALLEL (send_to_agents_parallel): when the parts are independent.
3. The subagents only see the messages you send them: include in each one all the
   information it needs (for example, the actual result of a previous step).
4. When you have the answers you need, give the final answer to the user.

Use list_subagents to see what each subagent does.
"""

    async def setup(self):
        """Set up the agent and add the coordination tools."""
        await super().setup()
        for tool in coordination_tools(self):
            self.add_tool(tool)

    # ------------------------------------------------------------------
    # Subagents
    # ------------------------------------------------------------------

    async def subagents(self) -> Dict[str, Optional[AgentCard]]:
        """The subagents (JID -> card, if it is in the directory)."""
        cards: Dict[str, AgentCard] = {}
        if self.discover_subagents or self.directory is not None:
            try:
                own = bare_jid(self.jid)
                listed = await self.find_agents()
                cards = {card.jid: card for card in listed if bare_jid(card.jid) != own}
            except Exception as e:
                logger.warning(f"The directory of agents could not be read: {e}")
        known = {agent_id: cards.get(bare_jid(agent_id)) for agent_id in sorted(self.subagent_ids)}
        if self.discover_subagents:
            for jid, card in sorted(cards.items()):
                if not any(bare_jid(agent_id) == jid for agent_id in known):
                    known[jid] = card
        return known

    async def resolve_subagent(self, agent_id: str) -> Optional[str]:
        """The subagent named ``agent_id`` (its JID as known by the coordinator), or ``None``."""
        wanted = bare_jid(agent_id)
        for known in self.subagent_ids:
            if known == agent_id or bare_jid(known) == wanted:
                return known
        if self.discover_subagents:
            for known in await self.subagents():
                if bare_jid(known) == wanted:
                    return known
        return None

    async def delegate(self, agent_id: str, message: str, conversation_id: Optional[str] = None) -> Optional[str]:
        """
        Send a task to a subagent and wait for its answer.

        Args:
            agent_id: The JID of the subagent.
            message: The task.
            conversation_id: The conversation of the coordinator: its tasks for the same
                subagent share a thread, so the subagent keeps their context.

        Returns:
            The answer, or ``None`` if it did not arrive in time.
        """
        self._working[agent_id] = self._working.get(agent_id, 0) + 1
        self.agent_status[agent_id] = "working"
        logger.info(f"Sending a task to {agent_id}")
        answer = None
        try:
            answer = await self.llm_behaviour.ask_agent(
                agent_id, message, conversation_id=conversation_id, timeout=self.subagent_response_timeout
            )
        finally:
            self._working[agent_id] -= 1
            if not self._working[agent_id]:
                del self._working[agent_id]
                self.agent_status[agent_id] = "idle" if answer is not None else "timeout"
        if answer is None:
            logger.warning(f"No answer from {agent_id} within {self.subagent_response_timeout}s")
        return answer

    def mark_task_completed(self) -> None:
        """
        Called by the ``complete_task`` tool. Nothing else is needed: the answer of the
        coordinator goes to whoever sent the task.
        """
        logger.info("Coordination completed")

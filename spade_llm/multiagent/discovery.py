"""Tools to find agents in the directory and ask them, chosen by the LLM at run time."""

import logging
from typing import Any, List, Optional

from ..tools.llm_tool import LLMTool
from .directory import AgentDirectory
from .requests import DEFAULT_REQUEST_TIMEOUT, bare_jid

logger = logging.getLogger("spade_llm.multiagent")


def _agent_of(tool_context: Any) -> Any:
    behaviour = getattr(tool_context, "behaviour", None)
    return getattr(behaviour, "agent", None)


def _directory_of(agent: Any) -> AgentDirectory:
    """The directory of an agent (an ``LLMAgent`` keeps one in ``agent.directory``)."""
    directory = getattr(agent, "directory", None)
    if isinstance(directory, AgentDirectory):
        return directory
    directory = AgentDirectory(agent)
    if hasattr(agent, "directory"):
        agent.directory = directory
    return directory


class FindAgentsTool(LLMTool):
    """
    A tool that searches the directory of agents (the cards published in PubSub).

    The LLM gets the JID, name, description and skills of each agent found, and can
    then ask them with an :class:`AskAgentTool`.
    """

    accepts_tool_context = True

    def __init__(self, name: str = "find_agents"):
        super().__init__(
            name=name,
            description=(
                "Search the directory of agents. Returns the agents (JID, description and skills) "
                "whose card contains all the words of the query; without a query, all of them."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Words to look for (optional)"},
                    "skill": {"type": "string", "description": "A skill the agents must have (optional)"},
                },
                "required": [],
            },
            func=self._find,
        )

    async def _find(self, query: str = "", skill: str = "", _tool_context: Any = None) -> str:
        agent = _agent_of(_tool_context)
        if agent is None:
            return "Error: the directory can only be used by a running agent"
        own = bare_jid(agent.jid)
        cards = [c for c in await _directory_of(agent).find(query or None, skill or None) if bare_jid(c.jid) != own]
        if not cards:
            return "No agents found."
        return "\n".join(f"- {card.summary()}" for card in cards)


class AskAgentTool(LLMTool):
    """
    A tool that sends a message to an agent (by its JID) and returns its answer.

    By default only the agents of the directory can be asked, so the LLM cannot write
    to any address. The requests of a conversation to the same agent share a thread.
    """

    accepts_tool_context = True

    def __init__(
        self,
        name: str = "ask_agent",
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        only_directory: bool = True,
    ):
        """
        Args:
            name: The name of the tool.
            timeout: Seconds to wait for the answer (``None`` waits forever).
            only_directory: Only ask the agents that are in the directory.
        """
        self.timeout = timeout
        self.only_directory = only_directory
        super().__init__(
            name=name,
            description="Send a request to another agent (by its JID) and get its answer.",
            parameters={
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "description": "The JID of the agent"},
                    "message": {
                        "type": "string",
                        "description": "The request for the agent, with all the information it needs",
                    },
                },
                "required": ["agent", "message"],
            },
            func=self._ask,
        )

    async def _ask(self, agent: str, message: str, _tool_context: Any = None) -> str:
        behaviour = getattr(_tool_context, "behaviour", None)
        own_agent = _agent_of(_tool_context)
        if behaviour is None or own_agent is None or not hasattr(behaviour, "ask_agent"):
            return f"Error: {self.name} can only be used by a running LLMAgent"
        if bare_jid(agent) == bare_jid(own_agent.jid):
            return "Error: an agent cannot ask itself"
        if self.only_directory and await _directory_of(own_agent).get(agent) is None:
            return f"Error: {agent} is not in the directory of agents (use find_agents)"
        answer = await behaviour.ask_agent(
            agent, message, conversation_id=_tool_context.conversation_id, timeout=self.timeout
        )
        if answer is None:
            return f"Error: {agent} did not answer within {self.timeout} seconds"
        return answer


def discovery_tools(timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT, only_directory: bool = True) -> List[LLMTool]:
    """
    The tools to find agents in the directory and ask them: ``find_agents`` and ``ask_agent``.

    Example:
        ```python
        assistant = LLMAgent("assistant@localhost", "pwd", provider=provider, tools=discovery_tools())
        ```
    """
    return [FindAgentsTool(), AskAgentTool(timeout=timeout, only_directory=only_directory)]

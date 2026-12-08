"""Another agent used as a tool: the LLM asks it something and gets its answer."""

import logging
from typing import Any, Optional

from ..tools.llm_tool import LLMTool
from .handoff import _identifier
from .requests import DEFAULT_REQUEST_TIMEOUT

logger = logging.getLogger("spade_llm.multiagent")


class AgentTool(LLMTool):
    """
    A tool that sends a message to another agent and returns its answer.

    The other agent can be any SPADE agent that answers in the thread of the message
    (an ``LLMAgent`` does). The requests of one conversation to the same agent share a
    thread, so that agent remembers what it was asked before in the conversation.
    The answer is received without polling, and several agents can be asked at the
    same time (parallel tool calls).

    Example:
        ```python
        translator = AgentTool("translator@localhost", description="Translates Spanish to English")
        assistant = LLMAgent("assistant@localhost", "pwd", provider=provider, tools=[translator])
        ```
    """

    accepts_tool_context = True

    def __init__(
        self,
        jid: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        keep_context: bool = True,
    ):
        """
        Args:
            jid: The JID of the agent.
            name: The name of the tool (default: ``ask_<name of the agent>``).
            description: What the agent does (the LLM reads it to choose the tool).
            timeout: Seconds to wait for the answer (``None`` waits forever).
            keep_context: Ask in the same thread during a conversation, so the agent
                keeps the context. With ``False`` each call is a new conversation.
        """
        self.jid = str(jid)
        self.timeout = timeout
        self.keep_context = keep_context
        local = self.jid.split("@", 1)[0]
        text = f"Ask the agent {self.jid} and get its answer."
        if description:
            text = f"{description} ({text})"
        super().__init__(
            name=name or f"ask_{_identifier(local)}",
            description=text,
            parameters={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "The request for the agent, with all the information it needs",
                    }
                },
                "required": ["message"],
            },
            func=self._ask,
        )

    async def _ask(self, message: str, _tool_context: Any = None) -> str:
        behaviour = getattr(_tool_context, "behaviour", None)
        if behaviour is None or not hasattr(behaviour, "ask_agent"):
            return f"Error: {self.name} can only be used by an LLMAgent"
        conversation_id = _tool_context.conversation_id if self.keep_context else None
        answer = await behaviour.ask_agent(self.jid, message, conversation_id=conversation_id, timeout=self.timeout)
        if answer is None:
            return f"Error: {self.jid} did not answer within {self.timeout} seconds"
        return answer

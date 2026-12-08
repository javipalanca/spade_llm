"""Handoff: an agent transfers a conversation to another agent, which goes on with it."""

import json
import logging
from typing import Any, Dict, List, Optional

from ..tools.llm_tool import LLMTool

logger = logging.getLogger("spade_llm.multiagent")

# Metadata of the messages of a handoff
HANDOFF_FROM = "handoff_from"
"""The agent that transferred the conversation (also in the answers of the new agent)."""
HANDOFF_REPLY_TO = "handoff_reply_to"
"""Who the answers of the conversation go to (the user)."""
HANDOFF_HISTORY = "handoff_history"
"""The conversation so far, as JSON (only the texts of the user and the assistant)."""
HANDOFF_NOTE = "handoff_note"
"""What the agent that transfers the conversation tells the next one."""


def get_handoff_metadata(msg: Any, key: str) -> Optional[str]:
    """A metadata value of a handoff in a message (``None`` if it has none)."""
    value = msg.get_metadata(key) if hasattr(msg, "get_metadata") else None
    return value if isinstance(value, str) and value else None


class Handoff(Exception):
    """
    Raised by a tool to transfer the conversation to another agent.

    The agent stops processing the message without answering it: the other agent
    receives the conversation and answers the user. The next messages of the user
    go to the other agent.
    """

    def __init__(self, to: str, note: Optional[str] = None):
        super().__init__(f"Handoff to {to}")
        self.to = str(to)
        self.note = note


class HandoffTool(LLMTool):
    """
    A tool that transfers the conversation to another agent.

    Example:
        ```python
        triage = LLMAgent(
            "triage@localhost", "pwd", provider=provider,
            system_prompt="Transfer billing questions to the billing agent.",
            tools=[HandoffTool("billing@localhost", description="Questions about invoices and payments")],
        )
        ```

    The other agent gets the history of the conversation and answers the user
    directly; :class:`~spade_llm.agent.ChatAgent` then talks to it. If the user still
    writes to the first agent, it forwards the messages.
    """

    def __init__(self, to: str, name: Optional[str] = None, description: Optional[str] = None):
        """
        Args:
            to: The JID of the agent that takes the conversation.
            name: The name of the tool (default: ``transfer_to_<name of the agent>``).
            description: When to use it (it is added to the description of the tool).
        """
        self.to = str(to)
        local = self.to.split("@", 1)[0]
        text = f"Transfer the conversation to the agent {self.to}, which goes on with it and answers the user."
        if description:
            text = f"{text} Use it for: {description}"

        async def transfer(note: str = "") -> str:
            raise Handoff(self.to, note or None)

        super().__init__(
            name=name or f"transfer_to_{_identifier(local)}",
            description=text,
            parameters={
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "What the next agent should know (optional)",
                    }
                },
                "required": [],
            },
            func=transfer,
        )


class ToolHandedOff:
    """Result of a tool call that raised a :class:`Handoff`."""

    def __init__(self, handoff: Handoff):
        self.handoff = handoff


class ConversationHandedOff(Exception):
    """A tool transferred the conversation to another agent."""

    def __init__(self, handoff: Handoff):
        super().__init__(str(handoff))
        self.handoff = handoff


def visible_history(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The texts of the user and the assistant in a history (without tool calls and results)."""
    history = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content and not message.get("tool_calls"):
            history.append({"role": role, "content": content})
    return history


def encode_history(history: List[Dict[str, str]]) -> str:
    return json.dumps(history, ensure_ascii=False)


def decode_history(text: Optional[str]) -> Optional[List[Dict[str, str]]]:
    """The history of a handoff message (``None`` if it has none or it is not valid)."""
    if not text:
        return None
    try:
        history = json.loads(text)
    except ValueError:
        logger.warning("Invalid handoff history: ignored")
        return None
    if not isinstance(history, list):
        return None
    return [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]


def _identifier(text: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in text) or "agent"

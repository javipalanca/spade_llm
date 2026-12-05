"""Interrupts: pause a conversation until someone answers a question.

A tool raises :class:`Interrupt` (through :meth:`ToolContext.interrupt`) to ask a
person or another agent something. The agent saves the conversation, sends the
question by XMPP and stops processing it. When the answer arrives (a message in
the thread of the interrupt) the tool is run again and ``interrupt()`` returns
the answer this time. Nothing waits in memory in between, so with a persistent
conversation store the conversation survives a restart of the agent.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

APPROVE_WORDS = {"y", "yes", "ok", "approve", "approved", "accept", "si", "sí", "s", "true", "1"}


class Interrupt(Exception):
    """
    Raised to pause the conversation until a question is answered.

    Args:
        question: The question to send.
        to: JID to send the question to. If ``None``, the agent's
            ``interrupt_to`` is used, or the sender of the message being answered.
        context: Optional extra information for whoever answers.
        kind: ``"input"`` (free answer) or ``"approval"`` (yes/no).
    """

    def __init__(self, question: str, to: Optional[str] = None, context: Optional[str] = None, kind: str = "input"):
        super().__init__(question)
        self.question = question
        self.to = to
        self.context = context
        self.kind = kind


def new_interrupt_id() -> str:
    """A new interrupt id (used as the XMPP thread of the question)."""
    return f"interrupt-{uuid.uuid4().hex[:12]}"


def is_approval(answer: Any) -> bool:
    """Whether an answer approves (``yes``, ``ok``, ``approve``...)."""
    if isinstance(answer, bool):
        return answer
    words = str(answer).strip().lower().split()
    return bool(words) and words[0].strip(".,!") in APPROVE_WORDS


@dataclass
class PendingInterrupt:
    """An interrupt waiting for its answer (saved with the conversation)."""

    interrupt_id: str
    conversation_id: str
    tool_call_id: str
    tool_name: str
    question: str
    to: str
    kind: str = "input"
    context: Optional[str] = None
    #: The message whose processing was interrupted (to reply to it when resuming)
    origin: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PendingInterrupt":
        return cls(**data)

    def format_question(self) -> str:
        """The body of the question message (the format the human expert web client understands)."""
        body = f"[Query {self.interrupt_id}] {self.question}"
        if self.context:
            body += f"\n\nContext: {self.context}"
        if self.kind == "approval":
            body += "\n\n(Reply 'yes' to approve or anything else to reject)"
        else:
            body += "\n\n(Please reply to this message to provide your answer)"
        return body

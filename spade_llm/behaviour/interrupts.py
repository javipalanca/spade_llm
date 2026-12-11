"""Interrupts of an LLMBehaviour: conversations paused until someone answers a question."""

import logging
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional

from spade.message import Message
from spade.template import BaseTemplate

from ..events import Publisher, no_publish, preview
from ..interrupts import Interrupt, PendingInterrupt, new_interrupt_id
from ..multiagent.handoff import HANDOFF_REPLY_TO, get_handoff_metadata
from ..tracing import inject_trace_context
from .conversations import ConversationManager

if TYPE_CHECKING:  # pragma: no cover
    from .llm_behaviour import LLMBehaviour

logger = logging.getLogger("spade_llm.behaviour")


def bare_jid(jid: Any) -> str:
    return str(jid or "").split("/", 1)[0].lower()


class ToolInterrupted:
    """Result of a tool call that raised an :class:`~spade_llm.interrupts.Interrupt`."""

    def __init__(self, interrupt: Interrupt):
        self.interrupt = interrupt


class ConversationInterrupted(Exception):
    """A tool interrupted the processing of a message."""

    def __init__(self, tool_name: str, tool_call_id: str, interrupt: Interrupt):
        super().__init__(interrupt.question)
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        self.interrupt = interrupt


#: The metadata of an answer given on behalf of who was asked (see ``LLMBehaviour.answer_interrupt``)
ANSWERED_VIA = "answered_via"


class InterruptAnswerTemplate(BaseTemplate):
    """Matches the answers to the pending interrupts of a behaviour (by thread)."""

    def __init__(self, behaviour: "LLMBehaviour"):
        self.behaviour = behaviour

    def match(self, message: Message) -> bool:
        return self.behaviour.is_interrupt_answer(message)


def message_summary(msg: Message) -> Dict[str, Any]:
    """What is kept of the message whose processing was interrupted."""
    return {
        "sender": str(msg.sender) if msg.sender else None,
        "to": str(msg.to) if msg.to else None,
        "thread": msg.thread,
        "body": msg.body,
        "metadata": dict(msg.metadata or {}),
    }


def original_message(pending: PendingInterrupt) -> Message:
    """The message whose processing was interrupted, to resume it."""
    origin = pending.origin or {}
    return Message(
        to=origin.get("to"),
        sender=origin.get("sender"),
        thread=origin.get("thread") or pending.conversation_id,
        body=origin.get("body"),
        metadata=dict(origin.get("metadata") or {}),
    )


class InterruptManager:
    """
    The interrupts of a behaviour waiting for an answer.

    An interrupt pauses its conversation and sends its question (in a message whose
    thread is the interrupt id). The interrupts are saved in the conversation store,
    so they can be answered after a restart.
    """

    def __init__(
        self,
        conversations: ConversationManager,
        send: Callable[[Message], Awaitable[None]],
        interrupt_to: Optional[str] = None,
        on_interrupt: Optional[Callable[[PendingInterrupt], None]] = None,
        publish: Publisher = no_publish,
    ):
        self.conversations = conversations
        #: Publishes the ``llm.interrupt*`` events (see :mod:`spade_llm.events`)
        self.publish = publish
        self.send = send
        self.interrupt_to = interrupt_to
        self.on_interrupt = on_interrupt
        #: Interrupts waiting for an answer, by interrupt id (= thread of the question)
        self.pending: Dict[str, PendingInterrupt] = {}

    @property
    def store(self):
        return self.conversations.store

    def answered_by(self, msg: Message) -> Optional[PendingInterrupt]:
        """The pending interrupt that a message answers (its thread is the interrupt id)."""
        return self.pending.get(msg.thread) if msg.thread else None

    def get_pending(self, conversation_id: Optional[str] = None) -> List[PendingInterrupt]:
        """The interrupts waiting for an answer (of a conversation, or all)."""
        return [p for p in self.pending.values() if conversation_id is None or p.conversation_id == conversation_id]

    def of_conversation(self, conversation_id: str) -> Optional[PendingInterrupt]:
        """The interrupt a conversation is waiting for."""
        interrupt_id = self.conversations.states.get(conversation_id, {}).get("interrupt_id")
        return self.pending.get(interrupt_id)

    async def restore(self) -> None:
        """Load the pending interrupts from the conversation store."""
        if self.store is None:
            return
        try:
            for data in await self.store.load_interrupts():
                pending = PendingInterrupt.from_dict(data)
                self.pending[pending.interrupt_id] = pending
        except Exception:
            logger.exception("Could not load the pending interrupts")
        if self.pending:
            logger.info("%d pending interrupts restored", len(self.pending))

    async def start(self, interrupted: ConversationInterrupted, msg: Message, conversation_id: str) -> None:
        """Pause a conversation: save the interrupt and send its question."""
        interrupt = interrupted.interrupt
        pending = PendingInterrupt(
            interrupt_id=new_interrupt_id(),
            conversation_id=conversation_id,
            tool_call_id=interrupted.tool_call_id,
            tool_name=interrupted.tool_name,
            question=interrupt.question,
            # A conversation received by handoff asks its user, not the agent that transferred it
            to=interrupt.to or self.interrupt_to or get_handoff_metadata(msg, HANDOFF_REPLY_TO) or str(msg.sender),
            kind=interrupt.kind,
            context=interrupt.context,
            origin=message_summary(msg),
        )
        self.pending[pending.interrupt_id] = pending
        self.conversations.mark_interrupted(conversation_id, pending.interrupt_id)
        if self.store is not None:
            try:
                await self.store.save_interrupt(pending.to_dict())
            except Exception:
                logger.exception("Could not save interrupt %s", pending.interrupt_id)

        logger.info(
            "Conversation %s interrupted by %s: asking %s (%s)",
            conversation_id,
            pending.tool_name,
            pending.to,
            pending.interrupt_id,
        )
        await self.send(self._question(pending))
        self.publish(
            "llm.interrupt",
            conversation=conversation_id,
            interrupt=pending.interrupt_id,
            tool=pending.tool_name,
            call=pending.tool_call_id,
            question=preview(pending.question),
            context=preview(pending.context),
            to=pending.to,
            type=pending.kind,
        )
        if self.on_interrupt:
            self.on_interrupt(pending)

    @staticmethod
    def _question(pending: PendingInterrupt) -> Message:
        question = Message(to=pending.to, thread=pending.interrupt_id, body=pending.format_question())
        question.set_metadata("message_type", "interrupt")
        question.set_metadata("interrupt_id", pending.interrupt_id)
        question.set_metadata("interrupt_kind", pending.kind)
        question.set_metadata("conversation_id", pending.conversation_id)
        # Understood by the human expert web interface
        question.set_metadata("type", "human_query")
        question.set_metadata("query_id", pending.interrupt_id)
        inject_trace_context(question)
        return question

    async def accept_answer(self, msg: Message, pending: PendingInterrupt) -> bool:
        """
        Take ``msg`` as the answer to ``pending`` if it still waits for one and the
        sender is who was asked. The conversation becomes active again.
        """
        if self.pending.get(pending.interrupt_id) is not pending:
            logger.info("Interrupt %s was already answered", pending.interrupt_id)
            return False
        if bare_jid(msg.sender) != bare_jid(pending.to):
            logger.warning(
                "Ignoring answer to interrupt %s from %s (expected %s)",
                pending.interrupt_id,
                msg.sender,
                pending.to,
            )
            return False
        del self.pending[pending.interrupt_id]
        if self.store is not None:
            try:
                await self.store.delete_interrupt(pending.interrupt_id)
            except Exception:
                logger.exception("Could not delete interrupt %s", pending.interrupt_id)
        self.conversations.mark_resumed(pending.conversation_id)
        self.publish(
            "llm.interrupt.answered",
            conversation=pending.conversation_id,
            interrupt=pending.interrupt_id,
            tool=pending.tool_name,
            answer=preview(msg.body),
            by=str(msg.sender) if msg.sender else None,
            via=msg.get_metadata(ANSWERED_VIA),
        )
        logger.info("Interrupt %s answered: resuming conversation %s", pending.interrupt_id, pending.conversation_id)
        return True

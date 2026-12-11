"""LLM Behaviour implementation for SPADE agents."""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from spade.behaviour import CyclicBehaviour
from spade.message import Message

from ..context import ContextManager, create_assistant_tool_call_message, create_system_message, create_user_message
from ..events import preview
from ..guardrails import (
    GuardrailResult,
    InputGuardrail,
    OutputGuardrail,
    apply_input_guardrails,
    apply_output_guardrails,
)
from ..hooks import CallbackContext, run_after_hooks, run_before_hooks
from ..interrupts import PendingInterrupt
from ..multiagent.handoff import (
    HANDOFF_FROM,
    HANDOFF_HISTORY,
    HANDOFF_NOTE,
    HANDOFF_REPLY_TO,
    ConversationHandedOff,
    Handoff,
    decode_history,
    encode_history,
    get_handoff_metadata,
    visible_history,
)
from ..multiagent.requests import (
    DEFAULT_REQUEST_TIMEOUT,
    ReplyReceiver,
    ReplyTemplate,
    RequestTracker,
    bare_jid,
    request_thread,
    send_request,
)
from ..persistence import ConversationStore
from ..providers.base_provider import BaseLLMProvider
from ..routing import RoutingFunction, RoutingResponse
from ..structured_output import ReadyForStructuredOutputTool
from ..tools import LLMTool
from ..tracing import current_trace_id, extract_trace_context, inject_trace_context, start_span
from ..usage import Usage
from ..utils import generate_conversation_id
from ..utils.conversation_utils import _current_conversation_id
from ..utils.delegation import Delegated
from .conversations import ConversationManager, ConversationState
from .interrupts import (
    ANSWERED_VIA,
    ConversationInterrupted,
    InterruptAnswerTemplate,
    InterruptManager,
    original_message,
)
from .model_client import ModelClient
from .tool_runner import ToolRunner

__all__ = ["LLMBehaviour", "ConversationState", "InterruptAnswerTemplate", "SOFT_TIMEOUT_FINAL_RESPONSE_NOTICE"]

logger = logging.getLogger("spade_llm.behaviour")


SOFT_TIMEOUT_FINAL_RESPONSE_NOTICE = (
    "Soft timeout reached. Stop calling tools and produce the final response now using only the "
    "information already gathered. If the available information is incomplete, say so briefly and "
    "give the best possible answer from the partial results."
)

FALLBACK_RESPONSE = "I'm sorry, I couldn't complete this request properly. Please try again or rephrase your query."

# The recipients of an answer, the transformation of its text and its extra metadata
Route = Tuple[List[str], Optional[Callable[[str], str]], Dict[str, Any]]


class LLMBehaviour(CyclicBehaviour):
    """
    A specialized behaviour for SPADE agents that integrates Large Language Models.

    This behaviour extends the CyclicBehaviour to:
    - Receive XMPP messages
    - Process and update the conversation context
    - Send prompts to LLM providers
    - Handle tool invocation
    - Send responses back with optional conditional routing
    - Apply input and output guardrails for content filtering

    The behaviour remains active throughout the agent's lifecycle,
    but individual conversations can be terminated based on conditions.

    It orchestrates the work of its components:

    - ``conversations`` (:class:`~spade_llm.behaviour.conversations.ConversationManager`):
      the state, usage and persistence of each conversation
    - ``model`` (:class:`~spade_llm.behaviour.model_client.ModelClient`): the LLM calls
    - ``tool_runner`` (:class:`~spade_llm.behaviour.tool_runner.ToolRunner`): the tool calls
    - ``interrupts`` (:class:`~spade_llm.behaviour.interrupts.InterruptManager`): the
      conversations waiting for an answer
    - ``requests`` (:class:`~spade_llm.multiagent.RequestTracker`): the requests to
      other agents waiting for their replies (see :meth:`ask_agent`)
    """

    provider = Delegated("model")
    stream_interval = Delegated("model")
    parallel_tool_calls = Delegated("tool_runner", "parallel")
    conversation_store = Delegated("conversations", "store")
    max_conversations = Delegated("conversations")
    on_conversation_end = Delegated("conversations", "on_end")
    interrupt_to = Delegated("interrupts")
    on_interrupt = Delegated("interrupts")

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        reply_to: Optional[str] = None,
        routing_function: Optional[RoutingFunction] = None,
        context_manager: Optional[ContextManager] = None,
        termination_markers: Optional[List[str]] = None,
        max_interactions_per_conversation: Optional[int] = None,
        on_conversation_end: Optional[Callable[[str, str], None]] = None,
        tools: Optional[List[LLMTool]] = None,
        input_guardrails: Optional[List[InputGuardrail]] = None,
        output_guardrails: Optional[List[OutputGuardrail]] = None,
        on_guardrail_trigger: Optional[Callable[[GuardrailResult], None]] = None,
        interaction_memory=None,
        output_schema: Optional[Any] = None,
        soft_timeout: Optional[float] = None,
        hard_timeout: Optional[float] = None,
        max_tool_iterations: int = 20,
        concurrent_conversations: bool = True,
        parallel_tool_calls: bool = True,
        hooks: Optional[List[Any]] = None,
        conversation_store: Optional[ConversationStore] = None,
        max_conversations: Optional[int] = None,
        interrupt_to: Optional[str] = None,
        on_interrupt: Optional[Callable[[PendingInterrupt], None]] = None,
        stream: bool = False,
        stream_interval: float = 0.2,
        trace: bool = True,
    ):
        """
        Initialize the LLM behaviour.

        Args:
            llm_provider: Provider for LLM integration (OpenAI, Gemini, etc.)
            reply_to: JID to send responses to. If None the reply is to the original sender
            routing_function: Optional function for conditional routing based on response content
            context_manager: Manager for conversation context (optional, will create new if None)
            termination_markers: List of strings that indicate conversation completion when present in LLM responses
            max_interactions_per_conversation: Maximum number of back-and-forth exchanges in a conversation
            on_conversation_end: Callback function when a conversation ends (receives conversation_id and reason)
            tools: Optional list of tools that can be used by the LLM
            input_guardrails: List of guardrails to apply to incoming messages
            output_guardrails: List of guardrails to apply to LLM responses
            on_guardrail_trigger: Callback when a guardrail blocks/modifies content
            interaction_memory: Optional AgentInteractionMemory instance for agent-to-agent memory
            output_schema: Optional Pydantic BaseModel for structured output
            soft_timeout: Seconds before the tool-call loop is interrupted and the agent is asked
                to synthesise a final answer from whatever it has gathered so far. The agent
                completes gracefully — one final LLM call is made with tools disabled.
            hard_timeout: Seconds before the entire message-processing coroutine is cancelled.
                Should be larger than soft_timeout to give the wrap-up call time to finish.
                If hit, a timeout error reply is sent and the conversation ends.
            max_tool_iterations: Maximum number of LLM calls with tool calls per message before
                a final answer is forced.
            concurrent_conversations: If True (default), each incoming message is processed in its
                own task, so a slow LLM call in one conversation does not block the others.
                Messages of the same conversation are still processed one at a time, in order.
                If False, messages are processed one after another (the behaviour waits for each).
            parallel_tool_calls: If True (default), the tool calls requested by the LLM in one turn
                are executed concurrently. Their results are added to the context in the order
                the LLM requested them.
            hooks: Objects with ``before_*``/``after_*`` methods called around each message,
                LLM call and tool call (see :class:`spade_llm.hooks.AgentHooks`).
            conversation_store: Where conversations are saved after each message and loaded
                from when they are not in memory (see :mod:`spade_llm.persistence`).
            max_conversations: Maximum number of conversations kept in memory. The least
                recently used ones are removed (and reloaded from the store when needed).
            interrupt_to: JID that receives the questions of interrupts and tool approvals
                when the tool does not name one. By default, the sender of the message.
            on_interrupt: Callback called when a conversation is interrupted (receives the
                :class:`~spade_llm.interrupts.PendingInterrupt`).
            stream: Send the text of the answer while the LLM generates it, in messages with
                ``message_type="llm_stream"`` (and ``stream_id``, ``seq`` metadata) to the
                receiver of the answer. The final answer is sent as usual and carries the
                same ``stream_id``. Not used with structured output, output guardrails
                (the text must be checked before it is sent) or a routing function.
            stream_interval: Seconds between stream messages: the text generated in that time
                is sent in one message.
            trace: Publish what the behaviour does (messages, LLM calls, tool calls,
                guardrails, interrupts...) as ``llm.*`` events in the agent's event bus,
                where the web interface shows them (see :mod:`spade_llm.events`). Needs a
                SPADE version with ``agent.events``; with older ones it does nothing.
        """
        super().__init__()
        self.context = context_manager or ContextManager()
        self.reply_to = reply_to
        self.routing_function = routing_function
        if routing_function and reply_to:
            logger.info("Both routing_function and reply_to provided. routing_function will take precedence.")

        self.termination_markers = termination_markers or ["<TASK_COMPLETE>", "<END>", "<DONE>"]
        self.max_interactions_per_conversation = max_interactions_per_conversation
        self.tools: List[LLMTool] = tools if tools is not None else []
        self.input_guardrails: List[InputGuardrail] = input_guardrails or []
        self.output_guardrails: List[OutputGuardrail] = output_guardrails or []
        self.on_guardrail_trigger = on_guardrail_trigger
        self.interaction_memory = interaction_memory
        self.output_schema = output_schema
        self.soft_timeout = soft_timeout
        self.hard_timeout = hard_timeout
        self.max_tool_iterations = max_tool_iterations
        self.concurrent_conversations = concurrent_conversations
        self.stream = stream
        if stream and output_guardrails:
            logger.warning("Streaming is disabled: the output guardrails must check the answer before it is sent")
        self._hooks: List[Any] = list(hooks or [])
        self.trace = trace

        # The components that do the work
        self.conversations = ConversationManager(
            self.context,
            store=conversation_store,
            max_conversations=max_conversations,
            on_end=on_conversation_end,
            publish=self.publish,
        )
        self.model = ModelClient(
            llm_provider,
            self.context,
            self._hooks,
            send=self._send,
            record_usage=self.conversations.record_usage,
            stream_interval=stream_interval,
            publish=self.publish,
        )
        self.tool_runner = ToolRunner(self, self.context, self._hooks, parallel=parallel_tool_calls)
        self.interrupts = InterruptManager(
            self.conversations,
            send=self._send,
            interrupt_to=interrupt_to,
            on_interrupt=on_interrupt,
            publish=self.publish,
        )

        # The requests to other agents waiting for their replies
        self.requests = RequestTracker()
        self._reply_receiver: Optional[ReplyReceiver] = None

        # One task per incoming message (with concurrent_conversations)
        self._pending_tasks: Set[asyncio.Task] = set()

    @property
    def hooks(self) -> List[Any]:
        """The hooks called around each message, LLM call and tool call."""
        return self._hooks

    @hooks.setter
    def hooks(self, hooks: List[Any]) -> None:
        self._hooks = self.model.hooks = self.tool_runner.hooks = hooks

    def publish(self, kind: str, /, **data: Any) -> None:
        """
        Publish an ``llm.*`` event in the agent's event bus (see :mod:`spade_llm.events`).

        Does nothing when ``trace`` is off, before the behaviour is added to an agent
        or when the agent has no event bus (SPADE versions before the web extensions).
        """
        if not self.trace:
            return
        events = getattr(getattr(self, "agent", None), "events", None)
        if events is None or not hasattr(events, "publish"):
            return
        try:
            if "trace_id" not in data:
                trace_id = current_trace_id()
                if trace_id:
                    data["trace_id"] = trace_id  # links the event to its distributed trace
            events.publish(kind, **data)
        except Exception:  # tracing must never break the agent
            logger.debug("Could not publish the event %s", kind, exc_info=True)

    def _guardrail_trigger(self, stage: str, conversation_id: str) -> Callable[[GuardrailResult], None]:
        """The ``on_trigger`` of the guardrails: publishes ``llm.guardrail`` and calls the user's callback."""

        def on_trigger(result: GuardrailResult) -> None:
            metadata = result.metadata if isinstance(result.metadata, dict) else {}
            self.publish(
                "llm.guardrail",
                conversation=conversation_id,
                stage=stage,
                guardrail=metadata.get("guardrail"),
                action=getattr(result.action, "value", str(result.action)),
                reason=result.reason,
                content=preview(result.content, 1000) if stage == "input" else None,
            )
            if self.on_guardrail_trigger:
                self.on_guardrail_trigger(result)

        return on_trigger

    async def _send(self, msg: Message) -> None:
        # Not ``self.send`` itself: it is looked up on each call (tests replace it)
        await self.send(msg)

    # ------------------------------------------------------------------
    # Receiving messages
    # ------------------------------------------------------------------

    async def run(self):
        """
        Main execution loop for the behaviour.
        Waits for messages, processes them with the LLM, and sends responses.
        The behaviour itself continues indefinitely, but individual conversations
        can be terminated based on configured conditions.

        With ``concurrent_conversations`` (the default) each message is processed in
        its own task and ``run()`` returns at once to receive the next message.
        """
        msg = await self.receive(timeout=10)
        if not msg:
            return
        if self.requests.is_reply(msg):
            return  # The reply to a request of this behaviour: the ReplyReceiver has it

        logger.debug("LLMBehaviour received message: %s", msg)
        pending = self.interrupts.answered_by(msg)
        if pending is not None:
            conversation_id = pending.conversation_id
            work = self._handle_interrupt_answer(msg, pending)
        else:
            conversation_id = generate_conversation_id(msg)
            work = self._handle_message(msg, conversation_id)

        if not self.concurrent_conversations:
            await work
            return

        task = asyncio.create_task(work, name=f"spade_llm-{conversation_id}")
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    async def wait_pending(self) -> None:
        """Wait until every message received so far has been processed."""
        while self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def on_start(self) -> None:
        """Start receiving the replies to the requests of this behaviour to other agents."""
        self._reply_receiver = ReplyReceiver(self.requests)
        self.agent.add_behaviour(self._reply_receiver, ReplyTemplate(self.requests))
        if self.trace:
            from ..web import install

            install(self.agent)  # the LLM inspector of the web interface

    async def on_end(self) -> None:
        """Cancel the messages still being processed when the behaviour ends."""
        tasks = list(self._pending_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        receiver, self._reply_receiver = self._reply_receiver, None
        if receiver is not None and self.agent is not None and self.agent.has_behaviour(receiver):
            self.agent.remove_behaviour(receiver)

    async def _handle_message(self, msg: Message, conversation_id: str) -> None:
        """
        Process one message holding the lock of its conversation.

        The lock keeps the messages of a conversation in order, while different
        conversations are processed at the same time.
        """
        try:
            async with self._conversation_scope(msg, conversation_id):
                await self._process_incoming_message(msg, conversation_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unexpected error processing a message of conversation %s", conversation_id)

    async def _handle_interrupt_answer(self, msg: Message, pending: PendingInterrupt) -> None:
        """Resume an interrupted conversation with the answer in ``msg``."""
        conversation_id = pending.conversation_id
        try:
            async with self._conversation_scope(msg, conversation_id):
                if not await self.interrupts.accept_answer(msg, pending):
                    return
                original = original_message(pending)
                ctx = self._callback_context(conversation_id, original)
                with self.tool_runner.resuming(pending.tool_call_id, pending.kind, msg.body or ""):
                    await self._answer(original, original, conversation_id, ctx, resume=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unexpected error resuming conversation %s", conversation_id)

    @asynccontextmanager
    async def _conversation_scope(self, msg: Message, conversation_id: str):
        """
        Everything around the processing of a message: the conversation lock and
        persistence (see :meth:`ConversationManager.scope`), the current conversation
        id and the ``invoke_agent`` span.
        """
        token = _current_conversation_id.set(conversation_id)
        try:
            async with self.conversations.scope(conversation_id):
                agent_name = str(self.agent.jid.bare) if getattr(self, "agent", None) else None
                with start_span(
                    f"invoke_agent {agent_name}" if agent_name else "invoke_agent",
                    kind="server",
                    parent=extract_trace_context(msg),
                    attributes={
                        "gen_ai.operation.name": "invoke_agent",
                        "gen_ai.agent.name": agent_name,
                        "gen_ai.conversation.id": conversation_id,
                        "spade_llm.message.sender": str(msg.sender) if msg.sender else None,
                    },
                ):
                    yield
        finally:
            _current_conversation_id.reset(token)

    async def _reply(self, msg: Message, body: str) -> None:
        reply = msg.make_reply()
        reply.body = body
        await self.send(self._address_reply(reply, msg))

    @staticmethod
    def _address_reply(reply: Message, msg: Message) -> Message:
        """
        A reply made with ``msg.make_reply()``, without the metadata of a handoff.

        If ``msg`` was transferred by another agent (handoff), the reply goes to the
        user of the conversation, not to that agent.
        """
        for key in (HANDOFF_REPLY_TO, HANDOFF_HISTORY, HANDOFF_NOTE):
            reply.metadata.pop(key, None)
        user = get_handoff_metadata(msg, HANDOFF_REPLY_TO)
        if user:
            reply.to = user
        return reply

    # ------------------------------------------------------------------
    # Processing a message
    # ------------------------------------------------------------------

    async def _process_incoming_message(self, msg: Message, conversation_id: str) -> None:
        """Apply limits and guardrails to a message and answer it with the LLM."""
        self.publish(
            "llm.message",
            conversation=conversation_id,
            sender=str(msg.sender) if msg.sender else None,
            body=preview(msg.body),
        )
        if not await self._accept_message(msg, conversation_id):
            return

        processed_content = await apply_input_guardrails(
            content=msg.body,
            message=msg,
            guardrails=self.input_guardrails,
            on_trigger=self._guardrail_trigger("input", conversation_id),
            send_reply=lambda reply: self._send(self._address_reply(reply, msg)),
        )
        if processed_content is None:
            # Message was blocked - the guardrail already sent a response
            return

        processed_msg = Message(
            to=str(msg.to), sender=str(msg.sender), thread=msg.thread, metadata=dict(msg.metadata or {})
        )
        processed_msg.body = processed_content
        self.context.add_message(processed_msg, conversation_id)
        await self._inject_interaction_memory(conversation_id)

        ctx = self._callback_context(conversation_id, processed_msg)
        await self._answer(processed_msg, msg, conversation_id, ctx)

    async def _accept_message(self, msg: Message, conversation_id: str) -> bool:
        """Whether the conversation can take one more message (if not, the sender is told why)."""
        conversation = self.conversations.start(conversation_id)
        if get_handoff_metadata(msg, HANDOFF_REPLY_TO):
            self._take_over(msg, conversation_id, conversation)

        # A conversation transferred to another agent goes on there
        if conversation["state"] == ConversationState.HANDED_OFF:
            await self._forward(msg, conversation_id, conversation)
            return False

        # An error or a timeout does not end the conversation for good: the next message goes on with it
        if conversation["state"] in (ConversationState.ERROR, ConversationState.TIMEOUT):
            self.conversations.reopen(conversation_id)

        # A conversation waiting for the answer to an interrupt cannot continue yet
        if conversation["state"] == ConversationState.INTERRUPTED:
            pending = self.interrupts.of_conversation(conversation_id)
            await self._reply(
                msg,
                f"This conversation is waiting for an answer from {pending.to if pending else 'someone'}. "
                "Please try again later.",
            )
            return False

        if conversation["state"] != ConversationState.ACTIVE:
            logger.info(
                f"Conversation {conversation_id} is already in state {conversation['state']}, not processing further"
            )
            return False

        conversation["interaction_count"] += 1
        conversation["last_activity"] = time.time()

        limit = self.max_interactions_per_conversation
        if limit and conversation["interaction_count"] > limit:
            self.conversations.end(conversation_id, ConversationState.MAX_INTERACTIONS_REACHED)
            await self._reply(msg, f"This conversation has reached the maximum limit of {limit} interactions.")
            return False
        return True

    async def _answer(
        self, processed_msg: Message, msg: Message, conversation_id: str, ctx: CallbackContext, resume: bool = False
    ) -> None:
        """Answer a message with the LLM, applying the hard timeout and replying on errors."""
        try:
            await self._answer_with_timeout(processed_msg, msg, conversation_id, ctx, resume)
        finally:
            self.model.end_stream(conversation_id)

    async def _answer_with_timeout(
        self, processed_msg: Message, msg: Message, conversation_id: str, ctx: CallbackContext, resume: bool
    ) -> None:
        try:
            async with asyncio.timeout(self.hard_timeout):
                await self._process_message_with_llm(processed_msg, conversation_id, ctx, resume)
        except asyncio.TimeoutError as e:
            if self.hard_timeout is None:
                await self._on_error(e, msg, conversation_id)
                return
            logger.error(
                f"Hard timeout ({self.hard_timeout}s) reached for conversation {conversation_id}. Sending timeout reply."
            )
            self._close_pending_tool_calls(conversation_id, "the request timed out")
            self.conversations.end(
                conversation_id, ConversationState.TIMEOUT, detail=f"Hard timeout of {self.hard_timeout}s"
            )
            await self._reply(
                msg,
                f"Request timed out after {self.hard_timeout} seconds. Partial results could not be collected in time.",
            )
        except Exception as e:
            await self._on_error(e, msg, conversation_id)

    async def _on_error(self, error: Exception, msg: Message, conversation_id: str) -> None:
        logger.exception("Error processing message of conversation %s: %s", conversation_id, error)
        self._close_pending_tool_calls(conversation_id, f"error ({type(error).__name__})")
        self.conversations.end(conversation_id, ConversationState.ERROR, detail=f"{type(error).__name__}: {error}")
        # Send an error message without internal details (they are in the log)
        await self._reply(msg, f"Error processing your message ({type(error).__name__}). Please try again later.")

    def _close_pending_tool_calls(self, conversation_id: str, reason: str) -> None:
        """
        Give a result to the tool calls left without one by an error or a timeout,
        so the history is valid for the LLM when the conversation goes on.
        """
        for call in self.tool_runner.pending_calls(conversation_id):
            self.context.add_tool_result(
                call["name"], f"The tool call did not finish: {reason}.", call["id"], conversation_id
            )

    def _callback_context(self, conversation_id: str, msg: Optional[Message]) -> CallbackContext:
        """The context given to hooks while a message of a conversation is processed."""
        return CallbackContext(
            conversation_id=conversation_id,
            message=msg,
            behaviour=self,
            state=self.conversations.get_data(conversation_id),
        )

    async def _process_message_with_llm(
        self, msg: Message, conversation_id: str, ctx: Optional[CallbackContext] = None, resume: bool = False
    ):
        """
        Process a message with the LLM, handling multiple sequential tool calls.

        Args:
            msg: The message to process
            conversation_id: The ID of the conversation
            ctx: Context for hooks and tools (created if not given)
            resume: Continue after an interrupt: run the pending tool calls first
        """
        if ctx is None:
            ctx = self._callback_context(conversation_id, msg)

        # A before_agent hook can answer without calling the LLM
        if not resume:
            hook_response = await run_before_hooks(self.hooks, "before_agent", ctx)
            if hook_response is not None:
                await self._finish_response(str(hook_response), msg, conversation_id, ctx, None)
                return

        try:
            text, structured = await self._tool_loop(ctx, resume)
        except ConversationInterrupted as interrupted:
            await self.interrupts.start(interrupted, msg, conversation_id)
            return
        except ConversationHandedOff as handed_off:
            await self._hand_off(handed_off.handoff, msg, conversation_id)
            return

        if structured:
            logger.info(f"Received structured response: {type(structured).__name__}")
            text = self._structured_to_text(structured)
        await self._finish_response(text or FALLBACK_RESPONSE, msg, conversation_id, ctx, structured)

    def _output_schema_for(self, conversation_id: str) -> Optional[Any]:
        """The schema of the answers of a conversation (its own, or the default one)."""
        return self.context.get_output_schema(conversation_id) or self.output_schema

    def _tools_for(
        self, conversation_id: str, output_schema: Optional[Any]
    ) -> Tuple[List[LLMTool], Optional[ReadyForStructuredOutputTool]]:
        """The tools of a conversation, with the ready signal tool for structured output with tools."""
        tools = self._prepare_tools_with_conversation_context(conversation_id)
        if not (output_schema and tools):
            return tools, None
        ready_signal_tool = ReadyForStructuredOutputTool(output_schema)
        logger.info(f"Injected {ReadyForStructuredOutputTool.TOOL_NAME} tool for structured output with tools")
        return tools + [ready_signal_tool], ready_signal_tool

    async def _call_model(
        self, ctx: CallbackContext, tools: Optional[List[LLMTool]], output_schema: Optional[Any], iteration: int
    ) -> Dict[str, Any]:
        """Call the LLM (see :meth:`ModelClient.call`), streaming the answer if it can be."""
        return await self.model.call(ctx, tools, output_schema, iteration, stream_to=self._stream_target(ctx))

    def _stream_target(self, ctx: CallbackContext) -> Optional[str]:
        """Who receives the text of the answer while it is generated (``None``: not streamed)."""
        if not self.stream or self.output_guardrails or self.routing_function is not None or ctx.message is None:
            return None
        return self._user_of(ctx.conversation_id, ctx.message)

    async def _tool_loop(self, ctx: CallbackContext, resume: bool) -> Tuple[Optional[str], Optional[Any]]:
        """
        Call the LLM and run the tools it asks for until it gives an answer.

        Returns:
            The text and the structured data of the answer.

        Raises:
            ConversationInterrupted: If a tool interrupted the conversation.
        """
        conversation_id = ctx.conversation_id
        output_schema = self._output_schema_for(conversation_id)
        tools, ready_signal_tool = self._tools_for(conversation_id, output_schema)
        # On resume, the tool calls left pending by an interrupt run first
        pending_calls = self.tool_runner.pending_calls(conversation_id) if resume else []

        text = structured = None
        iteration = 0
        start = time.monotonic()
        soft_timeout_reached = False
        while True:
            if pending_calls:
                tool_calls, pending_calls = pending_calls, []
                logger.info(f"Resuming {len(tool_calls)} pending tool calls")
            else:
                if iteration >= self.max_tool_iterations:
                    break
                iteration += 1
                logger.info(f"Tool processing iteration {iteration}/{self.max_tool_iterations}")
                if self.soft_timeout is not None and (time.monotonic() - start) >= self.soft_timeout:
                    soft_timeout_reached = True
                    logger.warning(
                        f"Soft timeout ({self.soft_timeout}s) reached after {iteration - 1} tool-call iterations. "
                        "Forcing final synthesis."
                    )
                    break

                response = await self._call_model(ctx, tools, output_schema, iteration)
                tool_calls = response.get("tool_calls", [])
                structured = response.get("structured")
                if not tool_calls:
                    text = response.get("text")
                    logger.info(f"LLM provided final response without tools: {(text or '(empty)')[:100]}...")
                    break
                logger.info(f"LLM requested {len(tool_calls)} tool calls in iteration {iteration}")
                # Keep the assistant message exactly as the provider returned it (text, reasoning,
                # thought signatures...): some models reject a history without them.
                assistant_msg = response.get("assistant_message") or create_assistant_tool_call_message(tool_calls)
                self.context.add_message_dict(assistant_msg, conversation_id)

            if await self.tool_runner.run_round(tool_calls, tools, ready_signal_tool, iteration, ctx):
                text, structured = await self._structured_output(ctx, output_schema, iteration)
                break

        if text is None and structured is None:
            text, structured = await self._force_final_response(ctx, iteration, start, soft_timeout_reached)
        return text, structured

    async def _structured_output(
        self, ctx: CallbackContext, output_schema: Any, iteration: int
    ) -> Tuple[Optional[str], Optional[Any]]:
        """Ask for the structured answer once the LLM signalled that it is ready."""
        logger.info("Generating structured output with parsing API")
        response = await self._call_model(ctx, None, output_schema, iteration + 1)
        structured = response.get("structured")
        if structured:
            logger.info(f"Successfully generated structured output: {type(structured).__name__}")
            return None, structured
        logger.warning("Failed to generate structured output after ready signal")
        return response.get("text"), None

    async def _force_final_response(
        self, ctx: CallbackContext, iteration: int, start: float, soft_timeout_reached: bool
    ) -> Tuple[Optional[str], Optional[Any]]:
        """Ask for an answer without tools: the loop ended (max iterations or soft timeout) without one."""
        conversation_id = ctx.conversation_id
        if iteration >= self.max_tool_iterations:
            logger.warning(f"Reached maximum tool iterations ({self.max_tool_iterations}), forcing final response")
        else:
            logger.warning(
                f"Loop exited after {time.monotonic() - start:.1f}s ({iteration} iterations) "
                "without final response — forcing synthesis from partial results."
            )
        if soft_timeout_reached:
            logger.warning("Appending soft-timeout completion notice to LLM context before final synthesis")
            self.context.add_message_dict(create_user_message(SOFT_TIMEOUT_FINAL_RESPONSE_NOTICE), conversation_id)
        response = await self._call_model(ctx, None, self._output_schema_for(conversation_id), iteration + 1)
        return response.get("text"), response.get("structured")

    @staticmethod
    def _structured_to_text(structured: Any) -> str:
        """The JSON of a structured answer, to send it."""
        if hasattr(structured, "model_dump_json"):
            return structured.model_dump_json()
        if hasattr(structured, "json"):
            return structured.json()
        return json.dumps(structured)

    # ------------------------------------------------------------------
    # Answering
    # ------------------------------------------------------------------

    async def _finish_response(
        self,
        final_response: str,
        msg: Message,
        conversation_id: str,
        ctx: CallbackContext,
        structured_response: Optional[Any],
    ) -> None:
        """Run the after_agent hooks and the output guardrails, then record and send the response."""
        final_response = str(await run_after_hooks(self.hooks, "after_agent", ctx, final_response))

        # Apply output guardrails before sending (skip for structured responses)
        if not structured_response:
            final_response = await apply_output_guardrails(
                content=final_response,
                original_message=msg,
                guardrails=self.output_guardrails,
                on_trigger=self._guardrail_trigger("output", conversation_id),
            )

        self.context.add_assistant_message(final_response, conversation_id)

        # Check for termination markers (only for text responses)
        if (
            not structured_response
            and final_response
            and any(marker in final_response for marker in self.termination_markers)
        ):
            self.conversations.end(conversation_id, ConversationState.COMPLETED)

        await self._send_response(final_response, msg, conversation_id, structured_response)

    def _route(self, response: str, original_msg: Message, conversation_id: str) -> Route:
        """The recipients of an answer, the transformation of its text and its extra metadata."""
        default: Route = ([self._user_of(conversation_id, original_msg)], None, {})
        if not self.routing_function:
            return default
        context = {"conversation_id": conversation_id, "state": self.conversations.states.get(conversation_id, {})}
        routing_result = self.routing_function(original_msg, response, context)
        if isinstance(routing_result, str):
            return [routing_result], None, {}
        if isinstance(routing_result, RoutingResponse):
            recipients = routing_result.recipients
            return (
                recipients if isinstance(recipients, list) else [recipients],
                routing_result.transform,
                routing_result.metadata or {},
            )
        return default

    async def _send_response(
        self, response: str, original_msg: Message, conversation_id: str, structured_data: Optional[Any] = None
    ) -> None:
        """
        Send response with optional conditional routing.

        Args:
            response: The LLM's response text (or JSON string for structured responses)
            original_msg: The original message received
            conversation_id: The conversation identifier
        """
        recipients, transform, metadata = self._route(response, original_msg, conversation_id)
        stream_id = self.model.end_stream(conversation_id)
        self.publish(
            "llm.response",
            conversation=conversation_id,
            recipients=[str(r) for r in recipients],
            text=preview(transform(response) if transform else response),
            structured=structured_data is not None,
        )
        # The answers of a conversation received by handoff say who transferred it
        handoff_from = (self.conversations.states.get(conversation_id) or {}).get("handoff_from")

        for recipient in recipients:
            reply = Message(to=recipient)
            reply.body = transform(response) if transform else response
            reply.thread = conversation_id
            # Mark as LLM message for proper template filtering
            reply.set_metadata("message_type", "llm")
            if stream_id:
                # The end of the text streamed for this answer
                reply.set_metadata("stream_id", stream_id)
            if handoff_from:
                reply.set_metadata(HANDOFF_FROM, handoff_from)
            for key, value in metadata.items():
                reply.set_metadata(key, value)
            # The receiver continues the trace of this conversation
            inject_trace_context(reply)

            logger.info(f"Sending response to {reply.to} with thread: {reply.thread}")
            try:
                await self.send(reply)
                logger.info(f"Response sent successfully to {reply.to}")
            except Exception as e:
                logger.error(f"Error sending response to {recipient}: {e}")

    def _user_of(self, conversation_id: str, msg: Message) -> str:
        """Who receives the answers of a conversation (without a routing function)."""
        record = self.conversations.states.get(conversation_id) or {}
        return record.get("reply_to") or self.reply_to or str(msg.sender)

    # ------------------------------------------------------------------
    # Other agents: requests and handoffs
    # ------------------------------------------------------------------

    async def ask_agent(
        self,
        to: str,
        body: str,
        conversation_id: Optional[str] = None,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        thread: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Send a message to another agent and wait for its answer (without polling).

        The answer is a message of that agent in the thread of the request (an
        ``LLMAgent`` answers so). Several requests can wait at the same time.

        Args:
            to: The JID of the agent.
            body: The text of the request.
            conversation_id: The conversation that asks: its requests to the same agent
                share a thread, so that agent keeps the context. ``None``: a new thread.
            timeout: Seconds to wait for the answer (``None`` waits forever).
            thread: The thread of the request (instead of the one of ``conversation_id``).
            metadata: Extra metadata of the request.

        Returns:
            The text of the answer, or ``None`` if it did not arrive in time.
        """
        if self._reply_receiver is None:
            raise RuntimeError("ask_agent() needs the behaviour to be running in an agent")
        reply = await send_request(
            self.requests,
            self._send,
            str(to),
            body,
            thread or request_thread(conversation_id, str(to)),
            timeout,
            metadata,
        )
        return None if reply is None else (reply.body or "")

    def _own_jid(self) -> str:
        return str(self.agent.jid.bare) if getattr(self, "agent", None) else ""

    async def _hand_off(self, handoff: Handoff, msg: Message, conversation_id: str) -> None:
        """
        Transfer a conversation to another agent: it gets the history and the last
        message, and answers the user. The conversation ends here (``HANDED_OFF``) and
        its next messages are forwarded to that agent.
        """
        record = self.conversations.start(conversation_id)
        user = record.get("reply_to") or self.reply_to or str(msg.sender)
        history = visible_history(self.context.get_conversation_history(conversation_id))
        # The last message of the user is sent as the body
        for index in range(len(history) - 1, -1, -1):
            if history[index]["role"] == "user":
                del history[index]
                break

        transfer = Message(to=handoff.to, body=msg.body or "", thread=conversation_id)
        transfer.set_metadata("message_type", "llm")
        transfer.set_metadata(HANDOFF_FROM, self._own_jid())
        transfer.set_metadata(HANDOFF_REPLY_TO, user)
        transfer.set_metadata(HANDOFF_HISTORY, encode_history(history))
        if handoff.note:
            transfer.set_metadata(HANDOFF_NOTE, handoff.note)
        inject_trace_context(transfer)
        await self.send(transfer)

        record["reply_to"] = user
        record["handed_off_to"] = handoff.to
        self.publish("llm.handoff", conversation=conversation_id, to=handoff.to, note=handoff.note)
        self.conversations.end(conversation_id, ConversationState.HANDED_OFF, detail=f"Transferred to {handoff.to}")
        logger.info("Conversation %s transferred to %s", conversation_id, handoff.to)

    def _take_over(self, msg: Message, conversation_id: str, conversation: Dict[str, Any]) -> None:
        """
        A message transferred by another agent: its answers go to the user. With the
        history (a handoff, not a forwarded message), the conversation is this agent's now.
        """
        conversation["reply_to"] = get_handoff_metadata(msg, HANDOFF_REPLY_TO)
        handoff_from = bare_jid(get_handoff_metadata(msg, HANDOFF_FROM))
        if handoff_from:
            conversation["handoff_from"] = handoff_from
        history = decode_history(get_handoff_metadata(msg, HANDOFF_HISTORY))
        if history is None:
            return
        self.context.import_conversation(conversation_id, {"messages": history})
        note = get_handoff_metadata(msg, HANDOFF_NOTE)
        if note:
            self.context.add_message_dict(
                create_system_message(
                    f"The agent {handoff_from} transferred this conversation to you. Its note: {note}"
                ),
                conversation_id,
            )
        if conversation["state"] == ConversationState.HANDED_OFF:
            conversation["state"] = ConversationState.ACTIVE
            conversation.pop("handed_off_to", None)
        logger.info("Conversation %s received from %s", conversation_id, handoff_from or "another agent")

    async def _forward(self, msg: Message, conversation_id: str, conversation: Dict[str, Any]) -> None:
        """Send a message of a conversation transferred to another agent to that agent."""
        target = conversation.get("handed_off_to")
        if not target:
            return
        if bare_jid(msg.sender) == bare_jid(target):
            logger.warning(
                "Message from %s in conversation %s, which was transferred to it: ignored", target, conversation_id
            )
            return
        forward = Message(to=target, body=msg.body or "", thread=conversation_id)
        forward.set_metadata("message_type", "llm")
        forward.set_metadata(HANDOFF_FROM, self._own_jid())
        forward.set_metadata(HANDOFF_REPLY_TO, get_handoff_metadata(msg, HANDOFF_REPLY_TO) or str(msg.sender))
        inject_trace_context(forward)
        await self.send(forward)
        logger.info("Message of conversation %s forwarded to %s", conversation_id, target)

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def get_conversation_data(self, conversation_id: str) -> Dict[str, Any]:
        """The per-conversation state used by hooks and tools (``CallbackContext.state``)."""
        return self.conversations.get_data(conversation_id)

    def get_usage(self, conversation_id: Optional[str] = None) -> Usage:
        """
        Tokens and cost of the LLM calls of a conversation, or of all conversations.

        Args:
            conversation_id: The conversation; ``None`` for the total of the behaviour.
        """
        return self.conversations.get_usage(conversation_id)

    def forget_conversation(self, conversation_id: str) -> None:
        """
        Remove a conversation from memory.

        With a conversation store it is loaded again when one of its messages
        arrives; without one, it starts from scratch. The total usage keeps its tokens.
        """
        self.conversations.forget(conversation_id)

    def reset_conversation(self, conversation_id: str) -> bool:
        """
        Reset a conversation to allow it to continue beyond its limits.

        Args:
            conversation_id: The ID of the conversation to reset

        Returns:
            bool: True if the conversation was reset, False if not found
        """
        return self.conversations.reset(conversation_id)

    def get_conversation_state(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current state of a conversation.

        Args:
            conversation_id: The ID of the conversation

        Returns:
            Dict or None: The conversation state if found, None otherwise
        """
        return self.conversations.states.get(conversation_id)

    # ------------------------------------------------------------------
    # Interrupts
    # ------------------------------------------------------------------

    def is_interrupt_answer(self, msg: Message) -> bool:
        """Whether a message answers a pending interrupt (its thread is the interrupt id)."""
        return self.interrupts.answered_by(msg) is not None

    async def answer_interrupt(self, interrupt_id: str, answer: str, via: str = "api") -> bool:
        """
        Answer a pending interrupt on behalf of whoever was asked (e.g. from the web
        interface): the conversation resumes as if they had answered.

        Args:
            interrupt_id: The interrupt (see :meth:`get_pending_interrupts`).
            answer: The answer (for an approval, ``"yes"`` approves it).
            via: Where the answer comes from (in the ``llm.interrupt.answered`` event).

        Returns:
            Whether the interrupt was waiting for an answer.
        """
        pending = self.interrupts.pending.get(interrupt_id)
        if pending is None:
            return False
        msg = Message(to=self._own_jid(), sender=pending.to, thread=interrupt_id, body=answer)
        msg.set_metadata(ANSWERED_VIA, via)
        await self.enqueue(msg)
        return True

    def get_pending_interrupts(self, conversation_id: Optional[str] = None) -> List[PendingInterrupt]:
        """The interrupts waiting for an answer (of a conversation, or all)."""
        return self.interrupts.get_pending(conversation_id)

    async def restore_interrupts(self) -> None:
        """Load the pending interrupts from the conversation store (called when the agent starts)."""
        await self.interrupts.restore()

    # ------------------------------------------------------------------
    # Tools, guardrails and memory
    # ------------------------------------------------------------------

    def register_tool(self, tool: LLMTool) -> None:
        """
        Register a tool with this behaviour.

        Args:
            tool: The tool to register
        """
        self.tools.append(tool)
        logger.info(f"Registered tool '{tool.name}' with behaviour")

    def get_tools(self) -> List[LLMTool]:
        """
        Get the list of tools registered with this behaviour.

        Returns:
            List of tools available to this behaviour
        """
        return self.tools

    def add_input_guardrail(self, guardrail: InputGuardrail) -> None:
        """
        Add an input guardrail to this behaviour.

        Args:
            guardrail: The input guardrail to add
        """
        self.input_guardrails.append(guardrail)
        logger.info(f"Added input guardrail '{guardrail.name}' to behaviour")

    def add_output_guardrail(self, guardrail: OutputGuardrail) -> None:
        """
        Add an output guardrail to this behaviour.

        Args:
            guardrail: The output guardrail to add
        """
        self.output_guardrails.append(guardrail)
        logger.info(f"Added output guardrail '{guardrail.name}' to behaviour")

    async def _inject_interaction_memory(self, conversation_id: str):
        """
        Inject relevant interaction memory into the context automatically.

        The memory of previous interactions is added (once) as a system message, so
        the agent knows what it learned without needing to explicitly recall it.

        Args:
            conversation_id: The conversation ID to check for memory
        """
        if not self.interaction_memory:
            return
        memory_summary = self.interaction_memory.get_context_summary(conversation_id)
        if not memory_summary:
            return
        already_injected = any(
            msg.get("role") == "system" and "Previous interaction notes:" in msg.get("content", "")
            for msg in self.context.get_conversation_history(conversation_id)
        )
        if not already_injected:
            self.context.add_message_dict(create_system_message(memory_summary), conversation_id)
            logger.info(f"Injected interaction memory for conversation {conversation_id}")

    def _prepare_tools_with_conversation_context(self, conversation_id: str) -> List[LLMTool]:
        """
        The tools of the behaviour, with the conversation id set in those that need it
        (memory tools store their information per conversation).
        """
        for tool in self.tools:
            if hasattr(tool, "set_conversation_id"):
                tool.set_conversation_id(conversation_id)
        return list(self.tools)

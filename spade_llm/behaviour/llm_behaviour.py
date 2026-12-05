"""LLM Behaviour implementation for SPADE agents."""

import asyncio
import json
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from spade.behaviour import CyclicBehaviour
from spade.message import Message

from ..context import (
    ContextManager,
    create_assistant_tool_call_message,
    create_user_message,
)
from ..guardrails import (
    GuardrailResult,
    InputGuardrail,
    OutputGuardrail,
    apply_input_guardrails,
    apply_output_guardrails,
)
from ..hooks import CallbackContext, ModelRequest, run_after_hooks, run_before_hooks
from ..persistence import ConversationStore
from ..providers.base_provider import BaseLLMProvider
from ..routing import RoutingFunction, RoutingResponse
from ..structured_output import ReadyForStructuredOutputTool
from ..tools import LLMTool
from ..tools.function_tool import FunctionTool, ToolContext
from ..tracing import extract_trace_context, inject_trace_context, provider_name, set_attributes, set_error, start_span
from ..usage import Usage
from ..utils import generate_conversation_id
from ..utils.conversation_utils import _current_conversation_id, get_current_conversation_id

logger = logging.getLogger("spade_llm.behaviour")


SOFT_TIMEOUT_FINAL_RESPONSE_NOTICE = (
    "Soft timeout reached. Stop calling tools and produce the final response now using only the "
    "information already gathered. If the available information is incomplete, say so briefly and "
    "give the best possible answer from the partial results."
)


class ConversationState:
    """Represents the state of a conversation or task."""

    ACTIVE = "active"
    COMPLETED = "completed"
    ERROR = "error"
    TIMEOUT = "timeout"
    MAX_INTERACTIONS_REACHED = "max_interactions_reached"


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
    """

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
        """
        super().__init__()
        self.provider = llm_provider
        self.context = context_manager or ContextManager()
        self.reply_to = reply_to
        self.routing_function = routing_function

        if self.routing_function and self.reply_to:
            logger.info("Both routing_function and reply_to provided. routing_function will take precedence.")

        # Conversation lifecycle management
        self.termination_markers = termination_markers or [
            "<TASK_COMPLETE>",
            "<END>",
            "<DONE>",
        ]
        self.max_interactions_per_conversation = max_interactions_per_conversation
        self.on_conversation_end = on_conversation_end

        # Store tools at the behaviour level
        self.tools: List[LLMTool] = tools if tools is not None else []

        # Guardrails
        self.input_guardrails: List[InputGuardrail] = input_guardrails or []
        self.output_guardrails: List[OutputGuardrail] = output_guardrails or []
        self.on_guardrail_trigger = on_guardrail_trigger

        # Interaction memory
        self.interaction_memory = interaction_memory

        # Structured output schemas
        self.output_schema = output_schema

        # Soft/hard timeouts for the tool-call loop
        self.soft_timeout = soft_timeout
        self.hard_timeout = hard_timeout

        self.max_tool_iterations = max_tool_iterations
        self.concurrent_conversations = concurrent_conversations
        self.parallel_tool_calls = parallel_tool_calls
        self.hooks: List[Any] = list(hooks or [])

        # Per-conversation state for hooks and tools (CallbackContext.state)
        self._conversation_states: Dict[str, Dict[str, Any]] = {}

        # Token usage and cost, per conversation and in total
        self._usage: Dict[str, Usage] = {}
        self._total_usage = Usage()

        # Persistence and memory limits
        self.conversation_store = conversation_store
        self.max_conversations = max_conversations
        self._recent_conversations: "OrderedDict[str, None]" = OrderedDict()

        # Track active conversations
        self._active_conversations: Dict[str, Dict[str, Any]] = {}

        # Concurrency: one task per incoming message, one lock per conversation
        self._pending_tasks: Set[asyncio.Task] = set()
        self._conversation_locks: Dict[str, Tuple[asyncio.Lock, int]] = {}

    async def run(self):
        """
        Main execution loop for the behaviour.
        Waits for messages, processes them with the LLM, and sends responses.
        The behaviour itself continues indefinitely, but individual conversations
        can be terminated based on configured conditions.

        With ``concurrent_conversations`` (the default) each message is processed in
        its own task and ``run()`` returns at once to receive the next message.
        """
        # Wait for incoming message
        msg = await self.receive(timeout=10)

        if not msg:
            return

        logger.debug("LLMBehaviour received message: %s", msg)
        conversation_id = generate_conversation_id(msg)

        if not self.concurrent_conversations:
            await self._handle_message(msg, conversation_id)
            return

        task = asyncio.create_task(
            self._handle_message(msg, conversation_id),
            name=f"spade_llm-{conversation_id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    async def wait_pending(self) -> None:
        """Wait until every message received so far has been processed."""
        while self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def on_end(self) -> None:
        """Cancel the messages still being processed when the behaviour ends."""
        tasks = list(self._pending_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _handle_message(self, msg: Message, conversation_id: str) -> None:
        """
        Process one message holding the lock of its conversation.

        The lock keeps the messages of a conversation in order (asyncio locks are
        fair, and tasks start in the order they were created), while different
        conversations are processed at the same time.
        """
        try:
            async with self._conversation_scope(msg, conversation_id):
                await self._process_incoming_message(msg, conversation_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unexpected error processing a message of conversation %s", conversation_id)

    @asynccontextmanager
    async def _conversation_scope(self, msg: Message, conversation_id: str):
        """
        Everything around the processing of a message: the conversation lock, the
        current conversation id, the ``invoke_agent`` span, loading the conversation
        from the store and saving it afterwards, and evicting old conversations.
        """
        lock, users = self._conversation_locks.get(conversation_id, (None, 0))
        if lock is None:
            lock = asyncio.Lock()
        self._conversation_locks[conversation_id] = (lock, users + 1)
        token = _current_conversation_id.set(conversation_id)
        try:
            async with lock:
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
                    await self._load_conversation(conversation_id)
                    try:
                        yield
                    finally:
                        self._touch(conversation_id)
                        await self._save_conversation(conversation_id)
        finally:
            _current_conversation_id.reset(token)
            lock, users = self._conversation_locks[conversation_id]
            if users > 1:
                self._conversation_locks[conversation_id] = (lock, users - 1)
            else:
                del self._conversation_locks[conversation_id]
            self._evict_conversations()

    # ------------------------------------------------------------------
    # Persistence and memory limits
    # ------------------------------------------------------------------

    def _snapshot(self, conversation_id: str) -> Dict[str, Any]:
        """Everything about a conversation that is saved in the store."""
        exported = self.context.export_conversation(conversation_id)
        usage = self._usage.get(conversation_id)
        return {
            "version": 1,
            "messages": exported["messages"],
            "metadata": exported["metadata"],
            "conversation": self._active_conversations.get(conversation_id),
            "state": self._conversation_states.get(conversation_id, {}),
            "usage": usage.to_dict() if usage else None,
        }

    def _restore(self, conversation_id: str, data: Dict[str, Any]) -> None:
        """Put a saved conversation back in memory."""
        self.context.import_conversation(conversation_id, data)
        if data.get("conversation"):
            self._active_conversations[conversation_id] = dict(data["conversation"])
        self._conversation_states[conversation_id] = dict(data.get("state") or {})
        if data.get("usage"):
            self._usage[conversation_id] = Usage.from_dict(data["usage"])

    async def _load_conversation(self, conversation_id: str) -> None:
        """Load a conversation from the store if it is not in memory."""
        if self.conversation_store is None or self._in_memory(conversation_id):
            return
        try:
            data = await self.conversation_store.load(conversation_id)
        except Exception:
            logger.exception("Could not load conversation %s from the store", conversation_id)
            return
        if data:
            self._restore(conversation_id, data)
            logger.info("Conversation %s loaded from the store", conversation_id)

    async def _save_conversation(self, conversation_id: str) -> None:
        """Save a conversation in the store (a checkpoint after each message)."""
        if self.conversation_store is None or not self._in_memory(conversation_id):
            return
        try:
            await self.conversation_store.save(conversation_id, self._snapshot(conversation_id))
        except Exception:
            logger.exception("Could not save conversation %s in the store", conversation_id)

    def _in_memory(self, conversation_id: str) -> bool:
        return conversation_id in self._active_conversations or self.context.has_conversation(conversation_id)

    def _touch(self, conversation_id: str) -> None:
        self._recent_conversations[conversation_id] = None
        self._recent_conversations.move_to_end(conversation_id)

    def _can_evict(self, conversation_id: str) -> bool:
        return conversation_id not in self._conversation_locks

    def _evict_conversations(self) -> None:
        """Forget the least recently used conversations beyond ``max_conversations``."""
        if not self.max_conversations:
            return
        excess = len(self._recent_conversations) - self.max_conversations
        for conversation_id in list(self._recent_conversations):
            if excess <= 0:
                break
            if not self._can_evict(conversation_id):
                continue
            self.forget_conversation(conversation_id)
            excess -= 1

    def forget_conversation(self, conversation_id: str) -> None:
        """
        Remove a conversation from memory.

        With a conversation store it is loaded again when one of its messages
        arrives; without one, it starts from scratch. The total usage keeps its tokens.
        """
        self.context.forget_conversation(conversation_id)
        self._active_conversations.pop(conversation_id, None)
        self._conversation_states.pop(conversation_id, None)
        self._usage.pop(conversation_id, None)
        self._recent_conversations.pop(conversation_id, None)
        logger.debug("Conversation %s removed from memory", conversation_id)

    async def _process_incoming_message(self, msg: Message, conversation_id: str) -> None:
        """Apply limits and guardrails to a message and answer it with the LLM."""
        # Initialize or retrieve conversation state
        if conversation_id not in self._active_conversations:
            self._active_conversations[conversation_id] = {
                "state": ConversationState.ACTIVE,
                "interaction_count": 0,
                "start_time": time.time(),
                "last_activity": time.time(),
            }

        conversation = self._active_conversations[conversation_id]

        # Check if conversation should be active
        if conversation["state"] != ConversationState.ACTIVE:
            logger.info(
                f"Conversation {conversation_id} is already in state {conversation['state']}, not processing further"
            )
            return

        # Update conversation tracking
        conversation["interaction_count"] += 1
        conversation["last_activity"] = time.time()

        # Check for max interactions
        if (
            self.max_interactions_per_conversation
            and conversation["interaction_count"] > self.max_interactions_per_conversation
        ):
            await self._end_conversation(conversation_id, ConversationState.MAX_INTERACTIONS_REACHED)

            reply = msg.make_reply()
            reply.body = f"This conversation has reached the maximum limit of {self.max_interactions_per_conversation} interactions."
            await self.send(reply)
            return

        # Apply input guardrails
        processed_content = await apply_input_guardrails(
            content=msg.body,
            message=msg,
            guardrails=self.input_guardrails,
            on_trigger=self.on_guardrail_trigger,
            send_reply=self.send,
        )
        if processed_content is None:
            # Message was blocked - the guardrail already sent a response
            return

        # Create a copy of the message with processed content
        processed_msg = Message(
            to=str(msg.to), sender=str(msg.sender), thread=msg.thread, metadata=dict(msg.metadata or {})
        )
        processed_msg.body = processed_content

        # Update context with processed message
        self.context.add_message(processed_msg, conversation_id)

        # Auto-inject interaction memory if available
        await self._inject_interaction_memory(conversation_id)

        ctx = self._callback_context(conversation_id, processed_msg)

        # Process the conversation with the LLM
        try:
            if self.hard_timeout is not None:
                try:
                    async with asyncio.timeout(self.hard_timeout):
                        await self._process_message_with_llm(processed_msg, conversation_id, ctx)
                except asyncio.TimeoutError:
                    logger.error(
                        f"Hard timeout ({self.hard_timeout}s) reached for conversation "
                        f"{conversation_id}. Sending timeout reply."
                    )
                    await self._end_conversation(conversation_id, ConversationState.TIMEOUT)
                    reply = msg.make_reply()
                    reply.body = (
                        f"Request timed out after {self.hard_timeout} seconds. "
                        "Partial results could not be collected in time."
                    )
                    await self.send(reply)
            else:
                await self._process_message_with_llm(processed_msg, conversation_id, ctx)
        except Exception as e:
            logger.exception("Error processing message of conversation %s: %s", conversation_id, e)
            await self._end_conversation(conversation_id, ConversationState.ERROR)

            # Send an error message without internal details (they are in the log)
            reply = msg.make_reply()
            reply.body = f"Error processing your message ({type(e).__name__}). Please try again later."
            await self.send(reply)

    def _callback_context(self, conversation_id: str, msg: Optional[Message]) -> CallbackContext:
        """The context given to hooks while a message of a conversation is processed."""
        state = self._conversation_states.setdefault(conversation_id, {})
        return CallbackContext(conversation_id=conversation_id, message=msg, behaviour=self, state=state)

    def get_conversation_data(self, conversation_id: str) -> Dict[str, Any]:
        """The per-conversation state used by hooks and tools (``CallbackContext.state``)."""
        return self._conversation_states.setdefault(conversation_id, {})

    async def _call_model(
        self,
        ctx: CallbackContext,
        tools: Optional[List[LLMTool]],
        output_schema: Optional[Any],
        iteration: int,
    ) -> Dict[str, Any]:
        """Call the LLM, running the ``before_model``/``after_model`` hooks."""
        request = ModelRequest(tools=list(tools or []), output_schema=output_schema, iteration=iteration)
        response = await run_before_hooks(self.hooks, "before_model", ctx, request)
        if response is None:
            model = getattr(self.provider, "model", None)
            with start_span(
                f"chat {model}" if model else "chat",
                kind="client",
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": provider_name(model),
                    "gen_ai.request.model": model,
                    "gen_ai.request.temperature": getattr(self.provider, "temperature", None),
                    "gen_ai.request.max_tokens": getattr(self.provider, "max_tokens", None),
                    "gen_ai.conversation.id": ctx.conversation_id,
                },
            ) as span:
                response = await self.provider.get_llm_response(
                    self.context, request.tools or None, ctx.conversation_id, request.output_schema
                )
                usage = response.get("usage") or {}
                set_attributes(
                    span,
                    {
                        "gen_ai.response.model": response.get("response_model"),
                        "gen_ai.response.id": response.get("response_id"),
                        "gen_ai.response.finish_reasons": [response["finish_reason"]]
                        if response.get("finish_reason")
                        else None,
                        "gen_ai.usage.input_tokens": usage.get("input_tokens"),
                        "gen_ai.usage.output_tokens": usage.get("output_tokens"),
                    },
                )
            self._record_usage(ctx.conversation_id, usage, response.get("cost"))
        return await run_after_hooks(self.hooks, "after_model", ctx, response)

    def _record_usage(self, conversation_id: str, usage: Dict[str, Any], cost: Optional[float]) -> None:
        self._usage.setdefault(conversation_id, Usage()).add(usage, cost)
        self._total_usage.add(usage, cost)

    def get_usage(self, conversation_id: Optional[str] = None) -> Usage:
        """
        Tokens and cost of the LLM calls of a conversation, or of all conversations.

        Args:
            conversation_id: The conversation; ``None`` for the total of the behaviour.
        """
        if conversation_id is None:
            return Usage(**self._total_usage.to_dict())
        return Usage(**self._usage.get(conversation_id, Usage()).to_dict())

    async def _process_message_with_llm(
        self, msg: Message, conversation_id: str, ctx: Optional[CallbackContext] = None
    ):
        """
        Process a message with the LLM, handling multiple sequential tool calls.

        Args:
            msg: The message to process
            conversation_id: The ID of the conversation
            ctx: Context for hooks and tools (created if not given)
        """
        if ctx is None:
            ctx = self._callback_context(conversation_id, msg)

        # A before_agent hook can answer without calling the LLM
        hook_response = await run_before_hooks(self.hooks, "before_agent", ctx)
        if hook_response is not None:
            await self._finish_response(str(hook_response), msg, conversation_id, ctx, None)
            return

        final_response = None
        structured_response = None
        max_tool_iterations = self.max_tool_iterations  # Limit to prevent infinite loops
        current_iteration = 0
        _loop_start = time.monotonic()  # wall-clock start for soft timeout
        soft_timeout_reached = False

        try:
            # Prepare tools with conversation context
            prepared_tools = self._prepare_tools_with_conversation_context(conversation_id)
            # Get output schema for this conversation (can be set per-conversation or use default)
            output_schema = self.context.get_output_schema(conversation_id) or self.output_schema

            # Handle structured outputs with the ready signal pattern
            ready_signal_tool = None
            if output_schema and prepared_tools:
                # When both output_schema and tools are specified, inject ready signal tool
                ready_signal_tool = ReadyForStructuredOutputTool(output_schema)
                prepared_tools = list(prepared_tools) + [ready_signal_tool]
                logger.info(f"Injected {ReadyForStructuredOutputTool.TOOL_NAME} tool for structured output with tools")

            # Track if we're ready to generate structured output
            structured_output_ready = False

            # Tool processing loop until a final response is obtained
            while final_response is None and current_iteration < max_tool_iterations:
                current_iteration += 1
                logger.info(f"Tool processing iteration {current_iteration}/{max_tool_iterations}")

                # Soft-timeout check: break before the next LLM call so the
                # existing force-final-response block below synthesises results.
                if self.soft_timeout is not None and (time.monotonic() - _loop_start) >= self.soft_timeout:
                    soft_timeout_reached = True
                    logger.warning(
                        f"Soft timeout ({self.soft_timeout}s) reached after "
                        f"{current_iteration - 1} tool-call iterations. "
                        "Forcing final synthesis."
                    )
                    break

                # Pass prepared tools to provider for this specific call
                llm_response = await self._call_model(ctx, prepared_tools, output_schema, current_iteration)

                tool_calls = llm_response.get("tool_calls", [])
                text_response = llm_response.get("text")
                structured_response = llm_response.get("structured")

                if not tool_calls:
                    final_response = text_response
                    logger.info(
                        f"LLM provided final response without tools: {final_response[:100] if final_response else '(empty)'}..."
                    )
                    break

                logger.info(f"LLM requested {len(tool_calls)} tool calls in iteration {current_iteration}")

                # Keep the assistant message exactly as the provider returned it (text, reasoning,
                # thought signatures...): some models reject a history without them.
                assistant_msg = llm_response.get("assistant_message") or create_assistant_tool_call_message(tool_calls)

                # Add the formatted message to context
                self.context.add_message_dict(assistant_msg, conversation_id)

                # The ready signal for structured output is always processed last
                ready_call = None
                if ready_signal_tool:
                    ready_call = next(
                        (tc for tc in tool_calls if tc.get("name") == ReadyForStructuredOutputTool.TOOL_NAME), None
                    )
                regular_calls = [tc for tc in tool_calls if tc is not ready_call]

                for tool_name, tool_id, result in await self._execute_tool_calls(
                    regular_calls, prepared_tools, current_iteration, ctx
                ):
                    self.context.add_tool_result(tool_name, result, tool_id, conversation_id)

                if ready_call is not None:
                    logger.info("LLM signaled readiness for structured output, switching to parsing API")
                    structured_output_ready = True
                    tool_id = (
                        ready_call.get("id") or f"call_{ReadyForStructuredOutputTool.TOOL_NAME}_{current_iteration}"
                    )
                    result = await ready_signal_tool.execute(**(ready_call.get("arguments") or {}))
                    self.context.add_tool_result(ready_call.get("name"), result, tool_id, conversation_id)

                # If the ready signal was detected, generate structured output
                if structured_output_ready:
                    logger.info("Generating structured output with parsing API")
                    structured_llm_response = await self._call_model(ctx, None, output_schema, current_iteration + 1)
                    structured_response = structured_llm_response.get("structured")
                    if structured_response:
                        logger.info(f"Successfully generated structured output: {type(structured_response).__name__}")
                        break
                    else:
                        logger.warning("Failed to generate structured output after ready signal")
                        final_response = structured_llm_response.get("text")
                        break

            # Handle case where the loop ended without a final response:
            # either max iterations was reached OR soft timeout fired.
            if final_response is None and structured_response is None:
                elapsed = time.monotonic() - _loop_start
                if current_iteration >= max_tool_iterations:
                    logger.warning(f"Reached maximum tool iterations ({max_tool_iterations}), forcing final response")
                else:
                    logger.warning(
                        f"Loop exited after {elapsed:.1f}s ({current_iteration} iterations) "
                        "without final response — forcing synthesis from partial results."
                    )
                if soft_timeout_reached:
                    logger.warning("Appending soft-timeout completion notice to LLM context before final synthesis")
                    self.context.add_message_dict(
                        create_user_message(SOFT_TIMEOUT_FINAL_RESPONSE_NOTICE),
                        conversation_id,
                    )
                output_schema = self.context.get_output_schema(conversation_id) or self.output_schema
                force_response = await self._call_model(ctx, None, output_schema, current_iteration + 1)
                final_response = force_response.get("text")
                structured_response = force_response.get("structured")

        except Exception as e:
            logger.error(f"Error in tool processing loop: {e}")
            # Instead of setting generic error message, re-raise to see actual error
            raise

        # Handle structured responses
        if structured_response:
            logger.info(f"Received structured response: {type(structured_response).__name__}")
            # Convert structured response to JSON string for transmission
            if hasattr(structured_response, "model_dump_json"):
                final_response = structured_response.model_dump_json()
            elif hasattr(structured_response, "json"):
                final_response = structured_response.json()
            else:
                final_response = json.dumps(structured_response)
            logger.debug(f"Structured response as JSON: {final_response}")

        if not final_response:
            final_response = (
                "I'm sorry, I couldn't complete this request properly. Please try again or rephrase your query."
            )

        await self._finish_response(final_response, msg, conversation_id, ctx, structured_response)

    async def _finish_response(
        self,
        final_response: str,
        msg: Message,
        conversation_id: str,
        ctx: CallbackContext,
        structured_response: Optional[Any],
    ) -> None:
        """Run the after_agent hooks and the output guardrails, then record and send the response."""
        final_response = await run_after_hooks(self.hooks, "after_agent", ctx, final_response)
        final_response = str(final_response)

        # Apply output guardrails before sending (skip for structured responses)
        if not structured_response:
            final_response = await apply_output_guardrails(
                content=final_response,
                original_message=msg,
                guardrails=self.output_guardrails,
                on_trigger=self.on_guardrail_trigger,
            )

        # Add assistant response to context before sending
        self.context.add_assistant_message(final_response, conversation_id)

        # Check for termination markers (only for text responses)
        if (
            not structured_response
            and final_response
            and any(marker in final_response for marker in self.termination_markers)
        ):
            await self._end_conversation(conversation_id, ConversationState.COMPLETED)

        await self._send_response(final_response, msg, conversation_id, structured_response)

    async def _execute_tool_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        tools: List[LLMTool],
        iteration: int,
        ctx: Optional[CallbackContext] = None,
    ) -> List[Tuple[str, str, Any]]:
        """
        Execute the tool calls of one LLM turn.

        Returns:
            (tool name, tool call id, result) for each call, in the order of ``tool_calls``.
            A failing or unknown tool gives ``{"error": ...}`` as its result.
        """

        async def run_one(tool_call: Dict[str, Any]) -> Tuple[str, str, Any]:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("arguments") or {}
            tool_id = tool_call.get("id") or f"call_{tool_name}_{iteration}"
            logger.info(f"Processing tool call: {tool_name} with args: {tool_args}")

            tool = next((t for t in tools if t.name == tool_name), None)
            if tool is None:
                error_msg = f"Tool {tool_name} not found"
                logger.error(error_msg)
                return tool_name, tool_id, {"error": error_msg}

            tool_ctx = ToolContext(
                conversation_id=ctx.conversation_id if ctx else (get_current_conversation_id() or ""),
                message=ctx.message if ctx else None,
                behaviour=self,
                state=ctx.state if ctx else {},
                tool_call_id=tool_id,
                tool_name=tool_name,
            )
            tool_args = dict(tool_args)
            with start_span(
                f"execute_tool {tool_name}",
                attributes={
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": tool_name,
                    "gen_ai.tool.call.id": tool_id,
                    "gen_ai.tool.type": "function",
                    "gen_ai.conversation.id": tool_ctx.conversation_id,
                },
            ) as span:
                result = await run_before_hooks(self.hooks, "before_tool", tool_ctx, tool, tool_args)
                if result is None:
                    try:
                        if isinstance(tool, FunctionTool):
                            result = await tool.execute(_tool_context=tool_ctx, **tool_args)
                        else:
                            result = await tool.execute(**tool_args)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        error_msg = f"Error executing tool {tool_name}: {str(e)}"
                        logger.error(error_msg)
                        set_error(span, e)
                        result = {"error": error_msg}
                    else:
                        logger.info(f"Tool {tool_name} executed successfully")
                result = await run_after_hooks(self.hooks, "after_tool", tool_ctx, tool, tool_args, result)
            return tool_name, tool_id, result

        if self.parallel_tool_calls and len(tool_calls) > 1:
            return list(await asyncio.gather(*(run_one(tc) for tc in tool_calls)))
        return [await run_one(tc) for tc in tool_calls]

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
        context = {
            "conversation_id": conversation_id,
            "state": self._active_conversations.get(conversation_id, {}),
        }

        # Determine recipients and transformations
        if self.routing_function:
            routing_result = self.routing_function(original_msg, response, context)

            if isinstance(routing_result, str):
                # Simple string routing
                recipients = [routing_result]
                transform = None
                metadata = {}
            elif isinstance(routing_result, RoutingResponse):
                # Advanced routing with RoutingResponse
                recipients = (
                    routing_result.recipients
                    if isinstance(routing_result.recipients, list)
                    else [routing_result.recipients]
                )
                transform = routing_result.transform
                metadata = routing_result.metadata or {}
            else:
                # Fallback to default behavior
                recipients = [self.reply_to or str(original_msg.sender)]
                transform = None
                metadata = {}
        else:
            # Traditional behavior when no routing function
            recipients = [self.reply_to or str(original_msg.sender)]
            transform = None
            metadata = {}

        # Send message to each recipient
        for recipient in recipients:
            reply = Message(to=recipient)
            reply.body = transform(response) if transform else response
            reply.thread = conversation_id

            # Mark as LLM message for proper template filtering
            reply.set_metadata("message_type", "llm")

            # Add any metadata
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

    async def _end_conversation(self, conversation_id: str, reason: str) -> None:
        """
        End a conversation and perform cleanup.

        Args:
            conversation_id: The ID of the conversation to end
            reason: The reason for ending the conversation
        """
        if conversation_id in self._active_conversations:
            self._active_conversations[conversation_id]["state"] = reason

            # Call the callback if provided
            if self.on_conversation_end:
                self.on_conversation_end(conversation_id, reason)

            logger.info(f"Conversation {conversation_id} ended: {reason}")

    def reset_conversation(self, conversation_id: str) -> bool:
        """
        Reset a conversation to allow it to continue beyond its limits.

        Args:
            conversation_id: The ID of the conversation to reset

        Returns:
            bool: True if the conversation was reset, False if not found
        """
        if conversation_id in self._active_conversations:
            self._active_conversations[conversation_id] = {
                "state": ConversationState.ACTIVE,
                "interaction_count": 0,
                "start_time": time.time(),
                "last_activity": time.time(),
            }
            return True
        return False

    def get_conversation_state(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current state of a conversation.

        Args:
            conversation_id: The ID of the conversation

        Returns:
            Dict or None: The conversation state if found, None otherwise
        """
        return self._active_conversations.get(conversation_id)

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

        This method checks if we have previous interaction memory for this conversation
        and adds it to the context as a system message so the agent is aware of
        previous learned information without needing to explicitly recall it.

        Args:
            conversation_id: The conversation ID to check for memory
        """
        if not self.interaction_memory:
            return

        # Get memory summary for this conversation
        memory_summary = self.interaction_memory.get_context_summary(conversation_id)

        if memory_summary:
            # Check if we've already injected memory for this conversation
            # to avoid duplicating it on every message
            conversation_history = self.context.get_conversation_history(conversation_id)

            # Check if any existing message contains this memory summary
            memory_already_injected = any(
                msg.get("role") == "system" and "Previous interaction notes:" in msg.get("content", "")
                for msg in conversation_history
            )

            if not memory_already_injected:
                # Inject memory as a system message
                from ..context._types import create_system_message

                memory_message = create_system_message(memory_summary)
                self.context.add_message_dict(memory_message, conversation_id)
                logger.info(f"Injected interaction memory for conversation {conversation_id}")

    def _prepare_tools_with_conversation_context(self, conversation_id: str):
        """
        Prepare tools with conversation context for execution.

        This ensures that memory tools have access to the current conversation_id
        so they can store information correctly.

        Args:
            conversation_id: The current conversation ID

        Returns:
            List of tools prepared with conversation context
        """
        prepared_tools = []

        for tool in self.tools:
            # Check if this is a memory tool that needs conversation context
            if hasattr(tool, "set_conversation_id"):
                tool.set_conversation_id(conversation_id)
            prepared_tools.append(tool)

        return prepared_tools

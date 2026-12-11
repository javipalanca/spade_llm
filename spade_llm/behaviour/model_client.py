"""Calls to the LLM of an LLMBehaviour: hooks, tracing, streaming and usage."""

import logging
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional

from spade.message import Message

from ..context import ContextManager
from ..events import Publisher, no_publish, preview, tool_calls_info
from ..hooks import CallbackContext, ModelRequest, run_after_hooks, run_before_hooks
from ..providers.base_provider import BaseLLMProvider
from ..tools import LLMTool
from ..tracing import inject_trace_context, provider_name, set_attributes, start_span

logger = logging.getLogger("spade_llm.behaviour")

SendFunction = Callable[[Message], Awaitable[None]]
UsageRecorder = Callable[[str, Dict[str, Any], Optional[float]], None]


class StreamSender:
    """
    Sends the text of an answer while it is generated, grouping it every ``interval`` seconds.

    One answer is one stream (one ``stream_id``), even if it takes several LLM calls:
    the ``seq`` of its messages keeps counting.
    """

    def __init__(self, send: SendFunction, to: str, conversation_id: str, interval: float):
        self.send = send
        self.to = to
        self.conversation_id = conversation_id
        self.stream_id = f"stream-{uuid.uuid4().hex[:12]}"
        self.interval = interval
        self.seq = 0
        self._buffer: List[str] = []
        self._last_sent = time.monotonic()

    async def feed(self, text: str) -> None:
        self._buffer.append(text)
        if time.monotonic() - self._last_sent >= self.interval:
            await self.flush()

    async def flush(self) -> None:
        if not self._buffer:
            return
        text, self._buffer = "".join(self._buffer), []
        self._last_sent = time.monotonic()
        chunk = Message(to=self.to, body=text, thread=self.conversation_id)
        chunk.set_metadata("message_type", "llm_stream")
        chunk.set_metadata("stream_id", self.stream_id)
        chunk.set_metadata("seq", str(self.seq))
        self.seq += 1
        inject_trace_context(chunk)
        try:
            await self.send(chunk)
        except Exception as e:  # a lost piece of the stream must not stop the answer
            logger.warning("Error sending stream message to %s: %s", self.to, e)


class ModelClient:
    """
    Calls the LLM for a behaviour.

    Each call runs the ``before_model``/``after_model`` hooks, is traced as a
    ``chat {model}`` span, records its usage and, when the answer is streamed,
    sends its text while it is generated.
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        context: ContextManager,
        hooks: List[Any],
        send: SendFunction,
        record_usage: UsageRecorder,
        stream_interval: float = 0.2,
        publish: Publisher = no_publish,
    ):
        self.provider = provider
        #: Publishes the ``llm.model.*`` events (see :mod:`spade_llm.events`)
        self.publish = publish
        self.context = context
        self.hooks = hooks
        self.send = send
        self.record_usage = record_usage
        self.stream_interval = stream_interval
        #: The stream of the answer being generated, per conversation
        self.streams: Dict[str, StreamSender] = {}

    async def call(
        self,
        ctx: CallbackContext,
        tools: Optional[List[LLMTool]],
        output_schema: Optional[Any],
        iteration: int,
        stream_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Call the LLM with the context of the conversation of ``ctx``.

        Args:
            ctx: The conversation and message being processed
            tools: The tools the LLM can call
            output_schema: The schema of a structured answer
            iteration: The number of the call while answering this message
            stream_to: Send the text to this JID while it is generated (not for
                structured answers, nor with providers that cannot stream)
        """
        request = ModelRequest(tools=list(tools or []), output_schema=output_schema, iteration=iteration)
        response = await run_before_hooks(self.hooks, "before_model", ctx, request)
        model = getattr(self.provider, "model", None)
        source = "hook"
        start = time.monotonic()
        if response is None:
            source = "provider"
            self.publish(
                "llm.model.request",
                conversation=ctx.conversation_id,
                iteration=iteration,
                model=model,
                tools=[tool.name for tool in request.tools],
                messages=len(self.context.get_conversation_history(ctx.conversation_id)),
                structured=getattr(request.output_schema, "__name__", None),
                stream=stream_to is not None,
            )
            try:
                response = await self._traced_call(ctx, request, stream_to)
            except Exception as e:
                self.publish(
                    "llm.model.error",
                    conversation=ctx.conversation_id,
                    iteration=iteration,
                    model=model,
                    error=f"{type(e).__name__}: {e}",
                    duration_ms=round((time.monotonic() - start) * 1000),
                )
                raise
            usage = response.get("usage") or {}
            self.record_usage(ctx.conversation_id, usage, response.get("cost"))
        response = await run_after_hooks(self.hooks, "after_model", ctx, response)
        usage = response.get("usage") or {}
        self.publish(
            "llm.model.response",
            conversation=ctx.conversation_id,
            iteration=iteration,
            model=response.get("response_model") or model,
            source=source,
            text=preview(response.get("text")),
            structured=preview(response.get("structured")),
            reasoning=preview(response.get("reasoning")),
            tool_calls=tool_calls_info(response.get("tool_calls")),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cost=response.get("cost"),
            finish_reason=response.get("finish_reason"),
            duration_ms=round((time.monotonic() - start) * 1000),
        )
        return response

    async def _traced_call(
        self, ctx: CallbackContext, request: ModelRequest, stream_to: Optional[str]
    ) -> Dict[str, Any]:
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
            response = await self._provider_call(ctx, request, stream_to)
            usage = response.get("usage") or {}
            finish_reason = response.get("finish_reason")
            set_attributes(
                span,
                {
                    "gen_ai.response.model": response.get("response_model"),
                    "gen_ai.response.id": response.get("response_id"),
                    "gen_ai.response.finish_reasons": [finish_reason] if finish_reason else None,
                    "gen_ai.usage.input_tokens": usage.get("input_tokens"),
                    "gen_ai.usage.output_tokens": usage.get("output_tokens"),
                },
            )
        return response

    async def _provider_call(
        self, ctx: CallbackContext, request: ModelRequest, stream_to: Optional[str]
    ) -> Dict[str, Any]:
        tools = request.tools or None
        stream = self._stream(ctx.conversation_id, request, stream_to)
        if stream is None:
            return await self.provider.get_llm_response(self.context, tools, ctx.conversation_id, request.output_schema)
        try:
            return await self.provider.stream_llm_response(
                self.context, tools, ctx.conversation_id, request.output_schema, on_text=stream.feed
            )
        finally:
            await stream.flush()

    def _stream(self, conversation_id: str, request: ModelRequest, stream_to: Optional[str]) -> Optional[StreamSender]:
        """The stream of the answer of a conversation, if this call is streamed."""
        if stream_to is None or request.output_schema is not None:
            return None
        if not getattr(self.provider, "supports_streaming", False):
            return None
        if conversation_id not in self.streams:
            self.streams[conversation_id] = StreamSender(self.send, stream_to, conversation_id, self.stream_interval)
        return self.streams[conversation_id]

    def end_stream(self, conversation_id: str) -> Optional[str]:
        """Close the stream of the answer of a conversation and return its id (if it had one)."""
        stream = self.streams.pop(conversation_id, None)
        return stream.stream_id if stream else None

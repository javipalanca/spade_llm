"""Unified LLM provider implementation for SPADE_LLM."""

import inspect
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

import litellm

from ..context import ContextManager
from ..tools import LLMTool
from .base_provider import BaseLLMProvider

logger = logging.getLogger("spade_llm.providers")


def _fields(obj: Any, name: str) -> Optional[Dict[str, Any]]:
    """A non-empty dict attribute of ``obj`` (e.g. ``provider_specific_fields``), or None."""
    value = getattr(obj, name, None)
    return value if isinstance(value, dict) and value else None


def _tool_call_to_dict(tc: Any) -> Dict[str, Any]:
    """A tool call returned by LiteLLM, as it is kept in the context (with its provider data)."""
    arguments = tc.function.arguments
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    function: Dict[str, Any] = {"name": tc.function.name, "arguments": arguments}
    function_fields = _fields(tc.function, "provider_specific_fields")
    if function_fields:
        function["provider_specific_fields"] = function_fields
    entry: Dict[str, Any] = {"id": tc.id, "type": "function", "function": function}
    fields = _fields(tc, "provider_specific_fields")
    if fields:
        entry["provider_specific_fields"] = fields
    return entry


def _assistant_message_to_dict(message: Any) -> Dict[str, Any]:
    """
    Convert an assistant message with tool calls returned by LiteLLM into a context message.

    Besides the tool calls it keeps the text and the provider-specific data the model
    needs to see again in the next turn: Gemini thought signatures
    (``provider_specific_fields``) and Anthropic thinking blocks.
    """
    content = getattr(message, "content", None)
    result: Dict[str, Any] = {
        "role": "assistant",
        "content": content if isinstance(content, str) and content else None,
        "tool_calls": [_tool_call_to_dict(tc) for tc in message.tool_calls or []],
    }
    thinking_blocks = getattr(message, "thinking_blocks", None)
    if isinstance(thinking_blocks, list) and thinking_blocks:
        result["thinking_blocks"] = thinking_blocks
    fields = _fields(message, "provider_specific_fields")
    if fields:
        result["provider_specific_fields"] = fields
    return result


def _tool_call_arguments(arguments: Any) -> Dict[str, Any]:
    """The arguments of a tool call (LiteLLM gives them as a JSON string)."""
    if not isinstance(arguments, str):
        return arguments
    try:
        return json.loads(arguments)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse tool arguments: {arguments}, error: {e}")
        return {}


def _parse_tool_calls(message: Any) -> List[Dict[str, Any]]:
    """The tool calls of an LLM message: ``{"id", "name", "arguments"}``."""
    logger.info(f"LLM suggested {len(message.tool_calls)} tool calls")
    tool_calls = []
    for tc in message.tool_calls:
        tool_call = {"id": tc.id, "name": tc.function.name, "arguments": _tool_call_arguments(tc.function.arguments)}
        tool_calls.append(tool_call)
        logger.debug(f"Tool call: {tool_call}")
    return tool_calls


def _parse_structured(message: Any, output_schema: Any) -> Dict[str, Any]:
    """The structured answer of an LLM message (``structured``), or its text if there is none."""
    # LiteLLM may return the parsed object, a refusal, or the JSON in the content
    if getattr(message, "parsed", None):
        logger.info(f"Successfully parsed structured output: {output_schema.__name__}")
        return {"structured": message.parsed}
    if getattr(message, "refusal", None):
        logger.warning(f"Model refused to provide structured output: {message.refusal}")
        return {"text": message.refusal}
    content = message.content or ""
    if not content:
        logger.warning("Structured parsing failed, falling back to text response")
        return {"text": content}
    try:
        structured = output_schema(**json.loads(content))
    except Exception as e:
        logger.warning(f"Failed to parse structured output from content: {e}")
        return {"text": content}
    logger.info(f"Parsed structured output from content: {output_schema.__name__}")
    return {"structured": structured}


def _usage_and_cost(response: Any, custom_llm_provider: Optional[str] = None) -> Dict[str, Any]:
    """Token usage, cost and response details of a LiteLLM response.

    ``custom_llm_provider`` is the provider of the configured model. Without it LiteLLM
    infers the provider from ``response.model``, the name the server returns, which
    usually has no prefix ("qwen4", "gpt-oss-120b") for OpenAI-compatible servers:
    LiteLLM then prints "Provider List: https://docs.litellm.ai/docs/providers" on
    every call before failing.
    """
    info: Dict[str, Any] = {}
    usage = getattr(response, "usage", None)
    if usage is not None:
        input_tokens = getattr(usage, "prompt_tokens", None) or 0
        output_tokens = getattr(usage, "completion_tokens", None) or 0
        info["usage"] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": getattr(usage, "total_tokens", None) or (input_tokens + output_tokens),
        }
    try:
        info["cost"] = (
            litellm.completion_cost(completion_response=response, custom_llm_provider=custom_llm_provider) or 0.0
        )
    except Exception:  # models without a known price
        info["cost"] = None
    info["response_model"] = getattr(response, "model", None)
    info["response_id"] = getattr(response, "id", None)
    try:
        info["finish_reason"] = response.choices[0].finish_reason
    except (AttributeError, IndexError):
        info["finish_reason"] = None
    return info


class LLMProvider(BaseLLMProvider):
    """
    Unified provider for different LLM services with a consistent interface using LiteLLM.
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 1.0,
        timeout: float = 600.0,
        max_tokens: Optional[int] = None,
        num_retries: int = 0,
        **kwargs,
    ):
        """
        Initialize the LLM provider with LiteLLM.

        Args:
            model: Model identifier in 'provider/model' format (see supported LLMs: https://docs.litellm.ai/docs/providers/)
            api_key: API key for the provider. Optional for local providers.
            base_url: Custom base URL for the API endpoint (for custom deployments)
            temperature: Sampling temperature
            timeout: Request timeout in seconds
            max_tokens: Maximum tokens to generate
            num_retries: Number of retries on failure
            **kwargs: Additional parameters passed to LiteLLM (e.g., fallbacks,
                             cache, custom_llm_provider, etc.)
        """
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.num_retries = num_retries
        self.kwargs = kwargs

        logger.info(f"Initializing provider with model: {self.model}")
        if self.base_url:
            logger.info(f"Using custom base URL: {self.base_url}")

    def _build_completion_kwargs(
        self,
        context: ContextManager,
        messages: Sequence[Any],
        tools: Optional[List[Dict[str, Any]]] = None,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build kwargs for LiteLLM completion call."""
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
            **self.kwargs,
        }

        if self.api_key:
            kwargs["api_key"] = self.api_key

        if self.base_url:
            kwargs["api_base"] = self.base_url

        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        metadata = context.get_tracing_metadata(conversation_id)
        kwargs["metadata"] = {
            "session_id": metadata.get("conversation_id"),
            "tags": [x for x in [metadata.get("sender_id"), metadata.get("receiver_id")] if x],
        }
        return kwargs

    async def get_llm_response(
        self,
        context: ContextManager,
        tools: Optional[List[LLMTool]] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Get complete response from the LLM including both text and tool calls.

        Args:
            context: The conversation context manager
            tools: Optional list of tools available for this specific call
            conversation_id: Optional conversation ID to retrieve specific conversation context
            output_schema: Optional Pydantic model for structured output

        Returns:
            Dictionary containing:
            - 'text': The text response (None if there are tool calls or structured output)
            - 'tool_calls': List of tool calls (empty if there are none)
            - 'structured': Parsed Pydantic model instance (None if no output_schema)
            - 'assistant_message': With tool calls, the assistant message to add to the
              context as returned by the model (text, thought signatures, thinking blocks)
            - 'usage': ``input_tokens``, ``output_tokens`` and ``total_tokens``
            - 'cost': Estimated cost in USD (None if the model has no known price)
            - 'response_model', 'response_id', 'finish_reason': Details of the response
        """
        prompt = context.get_prompt(conversation_id)
        logger.info(f"Sending prompt to {self.model}")
        logger.debug(f"Prompt: {prompt}")

        # Prepare tools if they are provided
        formatted_tools = None
        if tools:
            formatted_tools = [tool.to_openai_tool() for tool in tools]
            logger.debug(f"Available tools: {[tool['function']['name'] for tool in formatted_tools]}")

        try:
            # Build base completion kwargs
            completion_kwargs = self._build_completion_kwargs(context, prompt, formatted_tools, conversation_id)

            # Add response_format for structured output if provided and no tools
            use_parse_api = output_schema is not None and not formatted_tools
            if use_parse_api:
                logger.info(f"Using structured output with response_format: {output_schema.__name__}")
                completion_kwargs["response_format"] = output_schema

            # Call LiteLLM async completion
            response = await litellm.acompletion(**completion_kwargs)
            return self._parse_response(response, output_schema if use_parse_api else None)

        except Exception as e:
            logger.error(f"LLM completion error: {e}", exc_info=True)
            raise

    supports_streaming = True

    async def stream_llm_response(
        self,
        context: ContextManager,
        tools: Optional[List[LLMTool]] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Any] = None,
        on_text: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """
        Like :meth:`get_llm_response`, streaming the text of the answer.

        ``on_text`` is called with each piece of text as the model generates it (it can be
        a coroutine function). The result is the same as :meth:`get_llm_response`. With
        an ``output_schema`` the response is not streamed.
        """
        if output_schema is not None or on_text is None:
            return await self.get_llm_response(context, tools, conversation_id, output_schema)

        prompt = context.get_prompt(conversation_id)
        logger.info(f"Streaming prompt to {self.model}")
        formatted_tools = [tool.to_openai_tool() for tool in tools] if tools else None
        completion_kwargs = self._build_completion_kwargs(context, prompt, formatted_tools, conversation_id)
        try:
            stream = await litellm.acompletion(**completion_kwargs, stream=True)
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
                try:
                    delta = chunk.choices[0].delta.content
                except (AttributeError, IndexError):
                    delta = None
                if delta:
                    value = on_text(delta)
                    if inspect.isawaitable(value):
                        await value
            response = litellm.stream_chunk_builder(chunks, messages=prompt)
            return self._parse_response(response)
        except Exception as e:
            logger.error(f"LLM streaming error: {e}", exc_info=True)
            raise

    def _litellm_provider(self) -> Optional[str]:
        """The LiteLLM provider of the configured model ("openai" for "openai/qwen4")."""
        provider = self.kwargs.get("custom_llm_provider")
        if provider:
            return provider
        return self.model.split("/", 1)[0] if "/" in self.model else None

    def _parse_response(self, response: Any, output_schema: Optional[Any] = None) -> Dict[str, Any]:
        """Turn a LiteLLM response into the result of :meth:`get_llm_response`."""
        message = response.choices[0].message
        result = {"tool_calls": [], "text": None, "structured": None}
        result.update(_usage_and_cost(response, self._litellm_provider()))

        if output_schema is not None:
            result.update(_parse_structured(message, output_schema))
        elif getattr(message, "tool_calls", None):
            result["tool_calls"] = _parse_tool_calls(message)
            result["assistant_message"] = _assistant_message_to_dict(message)
        else:
            content = message.content or ""
            if content:
                logger.info(f"Received text response: {content[:100]}...")
            else:
                logger.warning("Received empty response from LLM")
            result["text"] = content
        return result

    # Legacy methods that delegate to the main method (for backwards compatibility)
    async def get_response(self, context: ContextManager, tools: Optional[List[LLMTool]] = None) -> Optional[str]:
        """
        Get a response from the LLM based on the current context.

        Args:
            context: The conversation context manager
            tools: Optional list of tools available for this specific call

        Returns:
            The LLM's response as a string, or None if tool calls should be processed first
        """
        response = await self.get_llm_response(context, tools)
        return response.get("text")

    async def get_tool_calls(
        self, context: ContextManager, tools: Optional[List[LLMTool]] = None
    ) -> List[Dict[str, Any]]:
        """
        Get tool calls from the LLM based on the current context.

        Args:
            context: The conversation context manager
            tools: Optional list of tools available for this specific call

        Returns:
            List of tool call specifications
        """
        response = await self.get_llm_response(context, tools)
        return response.get("tool_calls", [])

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of strings to generate embeddings for

        Returns:
            List of embedding vectors (one per input text)

        Raises:
            Exception: If the API call fails
        """
        logger.info(f"Generating embeddings for {len(texts)} texts using {self.model}")

        try:
            # Build embedding kwargs
            embedding_kwargs = {
                "model": self.model,
                "input": texts,
            }

            if self.api_key:
                embedding_kwargs["api_key"] = self.api_key

            if self.base_url:
                embedding_kwargs["api_base"] = self.base_url

            # Call LiteLLM async embedding
            response = await litellm.aembedding(**embedding_kwargs)

            # Extract embeddings from response
            embeddings = [item["embedding"] for item in response.data]

            logger.debug(
                f"Generated {len(embeddings)} embeddings, dimension: {len(embeddings[0]) if embeddings else 0}"
            )

            return embeddings

        except Exception as e:
            logger.error(f"Embedding error: {e}", exc_info=True)
            raise

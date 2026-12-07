"""An LLM provider with scripted responses, for tests and examples that run without an LLM."""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Union

from ..context import ContextManager
from ..tools import LLMTool
from .base_provider import BaseLLMProvider

logger = logging.getLogger("spade_llm.providers")

Response = Union[str, Dict[str, Any], List[Dict[str, Any]], Any]
ResponseFactory = Callable[[List[Dict[str, Any]], List[LLMTool]], Union[Response, Awaitable[Response]]]

_ids = itertools.count(1)


def tool_call(
    name: str, arguments: Optional[Dict[str, Any]] = None, /, *, call_id: Optional[str] = None, **kwargs: Any
) -> Dict[str, Any]:
    """
    A tool call for :class:`ScriptedProvider` responses.

    The arguments are given as keywords, or as a dict when a name clashes with
    the parameters of this function.

    Example:
        ```python
        provider = ScriptedProvider([tool_call("get_weather", city="Valencia"), "It is sunny."])
        tool_call("lookup", {"name": "Ana"}, call_id="call-1")
        ```
    """
    return {"id": call_id or f"call_{next(_ids)}", "name": name, "arguments": {**(arguments or {}), **kwargs}}


def _is_tool_call(response: Any) -> bool:
    return isinstance(response, dict) and "name" in response and "arguments" in response


def _tool_calls_result(tool_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The tool calls of a response, and the assistant message that asks for them."""
    calls = [dict(tc, id=tc.get("id") or f"call_{next(_ids)}") for tc in tool_calls]
    return {
        "tool_calls": calls,
        "assistant_message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments") or {})},
                }
                for tc in calls
            ],
        },
    }


def _structured_from_text(text: str, output_schema: Optional[Any]) -> Optional[Any]:
    """The text parsed with the output schema (a Pydantic model), if it is valid JSON for it."""
    if output_schema is None or not hasattr(output_schema, "model_validate_json"):
        return None
    try:
        return output_schema.model_validate_json(text)
    except Exception:
        return None


def _estimated_usage(text: Optional[str], messages: Optional[List[Dict[str, Any]]]) -> Dict[str, int]:
    """A rough estimate of the tokens: one per word."""
    output_tokens = len((text or "").split())
    input_tokens = sum(len(str(m.get("content") or "").split()) for m in messages or [])
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens}


class ScriptedProvider(BaseLLMProvider):
    """
    A provider that returns predefined responses instead of calling an LLM.

    Each call to the LLM takes the next response of the script:

    - a string: the text answer;
    - a tool call (:func:`tool_call`) or a list of them: the LLM asks to run tools;
    - a Pydantic model instance: structured output;
    - a dict as returned by providers (``text``, ``tool_calls``, ``structured``);
    - a function ``(messages, tools) -> response`` (sync or async), for answers that
      depend on the prompt.

    When the script is exhausted, ``default`` is used (a response or a function).
    The prompts received are kept in :attr:`calls`. When the answer is streamed,
    the words are given every ``stream_delay`` seconds, like an LLM writing.

    Example:
        ```python
        provider = ScriptedProvider(
            [tool_call("get_weather", city="Valencia"), "It is sunny in Valencia."]
        )
        agent = LLMAgent("assistant@localhost", "pwd", provider=provider, tools=[get_weather])
        ```
    """

    supports_streaming = True

    def __init__(
        self,
        responses: Iterable[Response] = (),
        default: Union[Response, ResponseFactory] = "OK",
        stream_delay: float = 0.0,
    ):
        self._script = list(responses)
        self.default = default
        self.stream_delay = stream_delay
        self.model = "scripted"
        #: One entry per LLM call: ``{"messages", "tools", "output_schema", "conversation_id"}``
        self.calls: List[Dict[str, Any]] = []

    def add_responses(self, *responses: Response) -> None:
        """Append responses to the script."""
        self._script.extend(responses)

    async def _next(self, messages: List[Dict[str, Any]], tools: List[LLMTool]) -> Response:
        response = self._script.pop(0) if self._script else self.default
        if callable(response) and not isinstance(response, type):
            response = response(messages, tools)
            if inspect.isawaitable(response):
                response = await response
        return response

    @staticmethod
    def _to_result(
        response: Response, output_schema: Optional[Any], messages: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """The result of an LLM call for a response of the script."""
        result: Dict[str, Any] = {"text": None, "tool_calls": [], "structured": None}
        if _is_tool_call(response):
            response = [response]
        if isinstance(response, list):
            result.update(_tool_calls_result(response))
        elif isinstance(response, dict):
            result.update(response)
        elif hasattr(response, "model_dump"):
            result["structured"] = response
        else:
            text = "" if response is None else str(response)
            structured = _structured_from_text(text, output_schema)
            if structured is not None:
                result["structured"] = structured
                return result
            result["text"] = text
        result.setdefault("usage", _estimated_usage(result.get("text"), messages))
        return result

    async def get_llm_response(
        self,
        context: ContextManager,
        tools: Optional[List[LLMTool]] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Any] = None,
    ) -> Dict[str, Any]:
        messages = context.get_prompt(conversation_id)
        self.calls.append(
            {
                "messages": messages,
                "tools": [t.name for t in tools or []],
                "output_schema": output_schema,
                "conversation_id": conversation_id,
            }
        )
        response = await self._next(messages, list(tools or []))
        result = self._to_result(response, output_schema, messages)
        logger.debug("Scripted response: %s", result)
        return result

    async def stream_llm_response(
        self,
        context: ContextManager,
        tools: Optional[List[LLMTool]] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Any] = None,
        on_text: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Like :meth:`get_llm_response`, giving the text to ``on_text`` word by word."""
        result = await self.get_llm_response(context, tools, conversation_id, output_schema)
        text = result.get("text")
        if on_text and text:
            words = text.split(" ")
            for i, word in enumerate(words):
                if i and self.stream_delay:
                    await asyncio.sleep(self.stream_delay)
                chunk = word if i == len(words) - 1 else word + " "
                value = on_text(chunk)
                if inspect.isawaitable(value):
                    await value
        return result

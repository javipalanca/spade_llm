"""Base provider for LLM integration."""

import inspect
import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

from ..context import ContextManager
from ..tools import LLMTool

logger = logging.getLogger("spade_llm.providers")


class BaseLLMProvider(ABC):
    """
    Abstract base class for LLM providers.

    This class defines the interface that all LLM providers must implement,
    allowing for consistent interaction regardless of the underlying LLM service.

    Providers are responsible for communication with LLM services only.
    Tools and capabilities are managed at the agent/behaviour level.
    """

    def __init__(self):
        """Initialize the LLM provider."""
        pass

    @abstractmethod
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
            output_schema: Optional Pydantic BaseModel class for structured output

        Returns:
            Dictionary containing:
            - 'text': The text response (None if there are tool calls or structured output)
            - 'tool_calls': List of tool calls (empty if there are none)
            - 'structured': Parsed Pydantic model instance (None if no output_schema)
        """
        pass

    #: Whether :meth:`stream_llm_response` gives the text while it is generated
    supports_streaming: bool = False

    async def stream_llm_response(
        self,
        context: ContextManager,
        tools: Optional[List[LLMTool]] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Any] = None,
        on_text: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """
        Like :meth:`get_llm_response`, calling ``on_text`` with the text as it is generated.

        Providers that cannot stream give the whole text at once (this default).
        """
        response = await self.get_llm_response(context, tools, conversation_id, output_schema)
        text = response.get("text")
        if on_text and text and not response.get("tool_calls"):
            value = on_text(text)
            if inspect.isawaitable(value):
                await value
        return response

    # Legacy methods that delegate to the new unified method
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

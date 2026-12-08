"""SPADE_LLM - Extension de SPADE para integrar Large Language Models en agentes."""

from . import rag
from .agent import ChatAgent, CoordinatorAgent, LLMAgent, RetrievalAgent
from .behaviour import HumanInteractionBehaviour, LLMBehaviour, RetrievalBehaviour
from .context import ContextManager
from .guardrails import (
    CompositeGuardrail,
    CustomFunctionGuardrail,
    Guardrail,
    GuardrailAction,
    GuardrailResult,
    InputGuardrail,
    KeywordGuardrail,
    LLMGuardrail,
    OutputGuardrail,
    RegexGuardrail,
)
from .hooks import AgentHooks, CallbackContext, ModelRequest
from .interrupts import Interrupt
from .memory import AgentInteractionMemory, AgentMemoryTool
from .multiagent import AgentCard, AgentDirectory, AgentTool, Handoff, HandoffTool, discovery_tools
from .persistence import (
    ConversationStore,
    InMemoryConversationStore,
    RedisConversationStore,
    SQLiteConversationStore,
)
from .providers import LLMProvider, ScriptedProvider, tool_call
from .routing import RoutingFunction, RoutingResponse
from .structured_output import ReadyForStructuredOutputTool
from .tools import FunctionTool, HumanInTheLoopTool, LangChainToolAdapter, LLMTool, RetrievalTool, ToolContext, tool
from .usage import Usage
from .utils import load_env_vars
from .version import __version__
from .workflows import (
    AgentStep,
    FunctionStep,
    HumanStep,
    Loop,
    Parallel,
    Route,
    Sequential,
    Workflow,
    WorkflowAgent,
)

__all__ = [
    "LLMBehaviour",
    "HumanInteractionBehaviour",
    "RetrievalBehaviour",
    "ContextManager",
    "LLMTool",
    "FunctionTool",
    "ToolContext",
    "tool",
    "HumanInTheLoopTool",
    # Hooks and interrupts
    "AgentHooks",
    "CallbackContext",
    "ModelRequest",
    "Interrupt",
    "LLMAgent",
    "ChatAgent",
    "CoordinatorAgent",
    # Multi-agent
    "AgentTool",
    "Handoff",
    "HandoffTool",
    "AgentCard",
    "AgentDirectory",
    "discovery_tools",
    "Workflow",
    "WorkflowAgent",
    "AgentStep",
    "FunctionStep",
    "HumanStep",
    "Sequential",
    "Parallel",
    "Loop",
    "Route",
    "LLMProvider",
    "ScriptedProvider",
    "tool_call",
    "load_env_vars",
    "RoutingFunction",
    "RoutingResponse",
    # Persistence
    "ConversationStore",
    "InMemoryConversationStore",
    "SQLiteConversationStore",
    "RedisConversationStore",
    # Memory
    "AgentInteractionMemory",
    "AgentMemoryTool",
    # Guardrails
    "Guardrail",
    "GuardrailAction",
    "GuardrailResult",
    "InputGuardrail",
    "OutputGuardrail",
    "CompositeGuardrail",
    "KeywordGuardrail",
    "LLMGuardrail",
    "RegexGuardrail",
    "CustomFunctionGuardrail",
    # RAG system
    "rag",
    "RetrievalAgent",
    "RetrievalTool",
    "LangChainToolAdapter",
    # Structured output
    "ReadyForStructuredOutputTool",
    "Usage",
    "__version__",
]

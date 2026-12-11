"""LLM-capable agent implementation for SPADE."""

import inspect
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from spade.agent import Agent
from spade.template import Template

from ..behaviour import LLMBehaviour
from ..behaviour.llm_behaviour import InterruptAnswerTemplate
from ..context import ContextManager
from ..context.management import ContextManagement
from ..guardrails import GuardrailResult, InputGuardrail, OutputGuardrail
from ..interrupts import PendingInterrupt
from ..mcp import MCPServerConfig, MCPToolAdapter, get_all_mcp_tools
from ..memory import AgentInteractionMemory, AgentMemoryTool
from ..multiagent.directory import AgentCard, AgentDirectory
from ..multiagent.requests import DEFAULT_REQUEST_TIMEOUT
from ..persistence import ConversationStore
from ..providers.base_provider import BaseLLMProvider
from ..routing import RoutingFunction
from ..tools import LLMTool
from ..usage import Usage
from ..utils.delegation import Delegated

logger = logging.getLogger("spade_llm.agent")


class LLMAgent(Agent):
    """
    A SPADE agent with integrated LLM capabilities.

    This agent extends the standard SPADE agent with:
    - Built-in LLM integration
    - Context management
    - Tool execution framework
    - MCP server support
    - Conditional routing based on LLM responses
    - Input and output guardrails for content filtering
    - Requests to other agents (:meth:`ask_agent`) and an agent card in the
      directory of agents (``directory=True``)
    """

    # The settings of the agent are kept by its behaviour (one copy of each)
    provider = Delegated("llm_behaviour")
    reply_to = Delegated("llm_behaviour")
    routing_function = Delegated("llm_behaviour")
    termination_markers = Delegated("llm_behaviour")
    max_interactions_per_conversation = Delegated("llm_behaviour")
    on_conversation_end = Delegated("llm_behaviour")
    input_guardrails = Delegated("llm_behaviour")
    output_guardrails = Delegated("llm_behaviour")
    on_guardrail_trigger = Delegated("llm_behaviour")
    interaction_memory = Delegated("llm_behaviour")
    output_schema = Delegated("llm_behaviour")
    soft_timeout = Delegated("llm_behaviour")
    hard_timeout = Delegated("llm_behaviour")
    hooks = Delegated("llm_behaviour")
    conversation_store = Delegated("llm_behaviour")

    def __init__(
        self,
        jid: str,
        password: str,
        provider: BaseLLMProvider,
        reply_to: Optional[str] = None,
        routing_function: Optional[RoutingFunction] = None,
        system_prompt: Optional[str] = None,
        context_management: Optional[ContextManagement] = None,
        mcp_servers: Optional[List[MCPServerConfig]] = None,
        tools: Optional[List[LLMTool]] = None,
        termination_markers: Optional[List[str]] = None,
        max_interactions_per_conversation: Optional[int] = None,
        on_conversation_end: Optional[Callable[[str, str], None]] = None,
        input_guardrails: Optional[List[InputGuardrail]] = None,
        output_guardrails: Optional[List[OutputGuardrail]] = None,
        on_guardrail_trigger: Optional[Callable[[GuardrailResult], None]] = None,
        interaction_memory: Union[bool, Tuple[bool, str]] = False,
        agent_base_memory: Union[bool, Tuple[bool, str]] = False,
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
        description: Optional[str] = None,
        skills: Optional[List[str]] = None,
        directory: bool = False,
        verify_security: bool = False,
        **kwargs,
    ):
        """
        Initialize an LLM-capable agent.

        Args:
            jid: The Jabber ID of the agent
            password: The password for the agent
            provider: The LLM provider to use
            reply_to: JID to send responses to. If None the reply is to the original sender
            routing_function: Optional function for conditional routing based on response content
            system_prompt: Optional system instructions for the LLM
            context_management: Optional context management strategy for controlling conversation history
            mcp_servers: Optional list of MCP server configurations
            tools: Optional list of tools the agent can use
            termination_markers: List of strings that mark conversation completion
            max_interactions_per_conversation: Maximum number of back-and-forth exchanges in a conversation
            on_conversation_end: Callback function when a conversation ends (receives conversation_id and reason)
            input_guardrails: List of guardrails to apply to incoming messages
            output_guardrails: List of guardrails to apply to LLM responses
            on_guardrail_trigger: Callback when a guardrail blocks/modifies content
            interaction_memory: Enable interaction memory. Can be:
                - bool: True/False (uses default path)
                - tuple: (True, "/custom/path") for custom path
            agent_base_memory: Enable agent base memory. Can be:
                - bool: True/False (uses default path)
                - tuple: (True, "/custom/path") for custom path
            output_schema: Optional Pydantic BaseModel for structured output.
                          If set, the agent's response will be structured according to this schema.
            soft_timeout: Seconds of wall-clock time before the tool-call loop is
                interrupted and the agent synthesises a final answer from partial
                results (one final LLM call is made with tools disabled).
            hard_timeout: Seconds before the entire processing coroutine is
                cancelled. Must be greater than soft_timeout to allow wrap-up.
                On expiry an error reply is sent and the conversation is closed.
            max_tool_iterations: Maximum number of LLM calls with tool calls per message
                before a final answer is forced.
            concurrent_conversations: Process different conversations at the same time
                (messages of one conversation are still processed in order).
            parallel_tool_calls: Execute the tool calls of one LLM turn concurrently.
            hooks: Objects with ``before_*``/``after_*`` methods called around each message,
                LLM call and tool call (see :class:`spade_llm.hooks.AgentHooks`).
            conversation_store: Saves the conversations after each message so they survive a
                restart (see :mod:`spade_llm.persistence`). Its namespace defaults to the JID.
            max_conversations: Maximum number of conversations kept in memory (least recently
                used ones are removed; with a store they are reloaded when needed).
            interrupt_to: JID asked when a tool needs approval or calls ``ctx.interrupt()``
                without naming who must answer. By default, the sender of the message.
            on_interrupt: Callback called when a conversation is interrupted.
            stream: Send the text of the answers while the LLM generates them (messages with
                ``message_type="llm_stream"``; :class:`ChatAgent` shows them as they arrive).
            stream_interval: Seconds between stream messages.
            trace: Publish what the agent does (messages, LLM calls, tool calls...) as
                ``llm.*`` events and show them in the LLM inspector of its web interface
                (``/spade/ext/llm/``). Needs SPADE 4.3 or later.
            description: What the agent does (in its card, for the agents that look for it).
            skills: Keywords of what the agent can do (in its card).
            directory: Publish the card of the agent in the directory of agents (the
                PubSub service ``pubsub.<domain>`` of the XMPP server) when it starts, and
                remove it when it stops. For another service, set
                ``agent.directory = AgentDirectory(agent, service=...)`` before starting it.
            verify_security: Whether to verify security certificates
            **kwargs: Other arguments of ``spade.agent.Agent`` (e.g. ``port``).
        """
        context_override = kwargs.pop("_context_override", None)
        super().__init__(jid, password, verify_security=verify_security, **self._agent_kwargs(kwargs))

        # Allow subclasses to inject custom context managers
        if context_override is not None:
            self.context = context_override
        else:
            self.context = ContextManager(system_prompt=system_prompt, context_management=context_management)
        self.context_management = context_management
        self.mcp_servers = mcp_servers or []
        self.description = description or ""
        self.skills: List[str] = list(skills or [])
        self._directory_option = directory
        #: The directory of agents (created when it is first used)
        self.directory: Optional[AgentDirectory] = None
        self._card_published = False

        # The tools of the agent (HumanInTheLoopTools are bound to it), shared with the behaviour
        self.tools: List[LLMTool] = []
        for tool in tools or []:
            self._register_tool(tool)
        interaction_memory = self._setup_memory(jid, interaction_memory, agent_base_memory)

        if conversation_store is not None and conversation_store.namespace is None:
            conversation_store.namespace = str(self.jid.bare)

        self.llm_behaviour = LLMBehaviour(
            llm_provider=provider,
            reply_to=reply_to,
            routing_function=routing_function,
            context_manager=self.context,
            termination_markers=termination_markers,
            max_interactions_per_conversation=max_interactions_per_conversation,
            on_conversation_end=on_conversation_end,
            tools=self.tools,
            input_guardrails=input_guardrails,
            output_guardrails=output_guardrails,
            on_guardrail_trigger=on_guardrail_trigger,
            interaction_memory=interaction_memory,
            output_schema=output_schema,
            soft_timeout=soft_timeout,
            hard_timeout=hard_timeout,
            max_tool_iterations=max_tool_iterations,
            concurrent_conversations=concurrent_conversations,
            parallel_tool_calls=parallel_tool_calls,
            hooks=hooks,
            conversation_store=conversation_store,
            max_conversations=max_conversations,
            interrupt_to=interrupt_to,
            on_interrupt=on_interrupt,
            stream=stream,
            stream_interval=stream_interval,
            trace=trace,
        )
        if trace:
            from ..web import install

            install(self)  # the LLM inspector of the web interface

    @staticmethod
    def _agent_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """The arguments of ``spade.agent.Agent`` in ``kwargs`` (the others are ignored, with a warning)."""
        agent_params = inspect.signature(Agent.__init__).parameters
        unknown = [k for k in kwargs if k not in agent_params]
        if unknown:
            logger.warning(f"Ignoring unknown LLMAgent arguments: {', '.join(unknown)}")
        return {k: v for k, v in kwargs.items() if k in agent_params}

    def _setup_memory(
        self,
        jid: str,
        interaction_memory: Union[bool, Tuple[bool, str]],
        agent_base_memory: Union[bool, Tuple[bool, str]],
    ) -> Optional[AgentInteractionMemory]:
        """
        Create the memories that are enabled and register their tools.

        Returns:
            The interaction memory, if it is enabled (it is given to the behaviour).
        """
        memory = None
        enabled, path = self._parse_memory_config(interaction_memory)
        if enabled:
            memory = AgentInteractionMemory(jid, path)
            self._register_tool(AgentMemoryTool(memory))
            logger.info(f"Enabled interaction memory for agent {jid} with path: {path or 'default'}")

        self.agent_base_memory = None
        enabled, path = self._parse_memory_config(agent_base_memory)
        if enabled:
            from ..memory.agent_base_memory import AgentBaseMemory
            from ..memory.agent_base_memory_tools import create_base_memory_tools

            self.agent_base_memory = AgentBaseMemory(jid, memory_path=path)
            for tool in create_base_memory_tools(self.agent_base_memory):
                self._register_tool(tool)
            logger.info(f"Enabled agent base memory for agent {jid} with path: {path or 'default'}")
        return memory

    async def setup(self):
        """Set up the agent with LLM behaviour and MCP tools."""
        logger.info(f"LLMAgent starting: {self.jid}")

        # Register MCP tools if MCP servers are configured
        if self.mcp_servers:
            await self._setup_mcp_tools()

        # Pending interrupts saved before a restart can still be answered
        await self.llm_behaviour.restore_interrupts()

        # LLM-targeted messages, and answers to the questions of interrupts
        template = Template()
        template.set_metadata("message_type", "llm")
        self.add_behaviour(self.llm_behaviour, template | InterruptAnswerTemplate(self.llm_behaviour))

        if self._directory_option:
            await self.publish_card()

    def card(self) -> AgentCard:
        """The card of the agent: its JID, description, skills and tools."""
        return AgentCard(
            jid=str(self.jid.bare),
            description=self.description,
            skills=list(self.skills),
            tools=[{"name": tool.name, "description": tool.description} for tool in self.tools],
        )

    async def publish_card(self) -> bool:
        """
        Publish (or update) the card of the agent in the directory of agents.

        Returns:
            Whether it was published (an error, e.g. a server without PubSub, is logged).
        """
        if self.directory is None:
            self.directory = AgentDirectory(self)
        try:
            self._card_published = await self.directory.publish(self.card())
        except Exception as e:
            logger.warning(f"The card of {self.jid.bare} could not be published: {e}")
            self._card_published = False
        return self._card_published

    async def find_agents(self, query: Optional[str] = None, skill: Optional[str] = None) -> List[AgentCard]:
        """
        The agents of the directory that match a search (see :meth:`AgentCard.matches`).

        Args:
            query: Words that must all appear in the card of the agent.
            skill: A skill the agent must have.
        """
        if self.directory is None:
            self.directory = AgentDirectory(self)
        return await self.directory.find(query, skill)

    async def ask_agent(
        self,
        to: str,
        body: str,
        timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT,
        thread: Optional[str] = None,
    ) -> Optional[str]:
        """
        Send a message to another agent and wait for its answer.

        Args:
            to: The JID of the agent.
            body: The text of the request.
            timeout: Seconds to wait for the answer (``None`` waits forever).
            thread: The thread of the request: the requests in the same thread are one
                conversation for the other agent. By default, a new one.

        Returns:
            The text of the answer, or ``None`` if it did not arrive in time.
        """
        return await self.llm_behaviour.ask_agent(to, body, timeout=timeout, thread=thread)

    async def stop(self, timeout: float = 5.0) -> None:
        """Stop the agent, remove its card and close its connections to MCP servers."""
        if self._card_published and self.directory is not None and self.is_alive():
            try:
                await self.directory.remove()
            except Exception as e:
                logger.warning(f"The card of {self.jid.bare} could not be removed: {e}")
            self._card_published = False
        await super().stop(timeout)
        await self._close_mcp_sessions()
        if self.conversation_store is not None:
            try:
                await self.conversation_store.close()
            except Exception as e:
                logger.warning(f"Error closing the conversation store: {e}")

    async def _close_mcp_sessions(self) -> None:
        """Close the (shared) sessions of the MCP tools of this agent."""
        sessions = {id(t.session): t.session for t in self.tools if isinstance(t, MCPToolAdapter)}
        for session in sessions.values():
            try:
                await session.close()
            except Exception as e:
                logger.warning(f"Error closing MCP session {session.config.name}: {e}")

    async def _setup_mcp_tools(self):
        """Set up tools from configured MCP servers."""
        try:
            # Get tools from all MCP servers
            mcp_tools = await get_all_mcp_tools(self.mcp_servers)

            # Add each tool to the agent's tools list
            for tool in mcp_tools:
                self.add_tool(tool)

            logger.info(f"Registered {len(mcp_tools)} MCP tools from {len(self.mcp_servers)} servers")
        except Exception as e:
            logger.error(f"Error setting up MCP tools: {e}")

    def _parse_memory_config(self, memory_config: Union[bool, Tuple[bool, str]]) -> Tuple[bool, Optional[str]]:
        """
        Parse memory configuration parameter.

        Args:
            memory_config: Can be:
                - bool: True/False (uses default path)
                - tuple: (enabled, custom_path)

        Returns:
            Tuple of (enabled, path)
        """
        if isinstance(memory_config, bool):
            return memory_config, None
        elif isinstance(memory_config, tuple) and len(memory_config) == 2:
            enabled, path = memory_config
            if isinstance(enabled, bool) and isinstance(path, str):
                return enabled, path
            else:
                logger.warning(f"Invalid memory config tuple format: {memory_config}. Using default.")
                return False, None
        else:
            logger.warning(f"Invalid memory config type: {type(memory_config)}. Expected bool or tuple.")
            return False, None

    def _register_tool(self, tool: LLMTool):
        """
        Internal method to register a tool and handle special setup.

        Args:
            tool: The tool to register
        """
        # Check if it's a HumanInTheLoopTool and bind it to this agent
        if hasattr(tool, "set_agent") and callable(getattr(tool, "set_agent")):
            tool.set_agent(self)

        self.tools.append(tool)

    def add_tool(self, tool: LLMTool):
        """
        Add a tool to the agent.

        Args:
            tool: The tool to add
        """
        self._register_tool(tool)
        # The behaviour normally shares the agent's tool list: register it there
        # only if it has a list of its own (a tool must not be offered twice)
        if self.llm_behaviour.tools is not self.tools and tool not in self.llm_behaviour.tools:
            self.llm_behaviour.register_tool(tool)

    def reset_conversation(self, conversation_id: str) -> bool:
        """
        Reset a conversation to allow it to continue beyond its limits.

        Args:
            conversation_id: The ID of the conversation to reset

        Returns:
            bool: True if the conversation was reset, False if not found
        """
        return self.llm_behaviour.reset_conversation(conversation_id)

    def get_conversation_state(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current state of a conversation.

        Args:
            conversation_id: The ID of the conversation

        Returns:
            Dict or None: The conversation state if found, None otherwise
        """
        return self.llm_behaviour.get_conversation_state(conversation_id)

    def get_tools(self) -> List[LLMTool]:
        """
        Get the list of tools available to this agent.

        Returns:
            List of tools
        """
        return self.tools

    def get_pending_interrupts(self, conversation_id: Optional[str] = None) -> List[PendingInterrupt]:
        """The interrupts waiting for an answer (of a conversation, or all)."""
        return self.llm_behaviour.get_pending_interrupts(conversation_id)

    def forget_conversation(self, conversation_id: str) -> None:
        """Remove a conversation from memory (with a store, it is reloaded when needed)."""
        self.llm_behaviour.forget_conversation(conversation_id)

    def get_usage(self, conversation_id: Optional[str] = None) -> Usage:
        """
        Tokens and estimated cost of the LLM calls of a conversation, or of the whole agent.

        Args:
            conversation_id: The conversation; ``None`` for the total of the agent.
        """
        return self.llm_behaviour.get_usage(conversation_id)

    def add_hook(self, hook: Any) -> None:
        """Add a hook (see :class:`spade_llm.hooks.AgentHooks`); it runs after the existing ones."""
        self.hooks.append(hook)

    def add_input_guardrail(self, guardrail: InputGuardrail):
        """
        Add an input guardrail to the agent.

        Args:
            guardrail: The input guardrail to add
        """
        self.llm_behaviour.add_input_guardrail(guardrail)

    def add_output_guardrail(self, guardrail: OutputGuardrail):
        """
        Add an output guardrail to the agent.

        Args:
            guardrail: The output guardrail to add
        """
        self.llm_behaviour.add_output_guardrail(guardrail)

    def get_context_stats(self, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get context management statistics for a conversation.

        Args:
            conversation_id: Optional ID of the conversation to get stats for

        Returns:
            Dictionary with context management statistics
        """
        return self.context.get_context_stats(conversation_id)

    def update_context_management(self, new_context_management: ContextManagement) -> None:
        """
        Update the context management strategy.

        Args:
            new_context_management: New context management strategy to use
        """
        self.context_management = new_context_management
        self.context.update_context_management(new_context_management)

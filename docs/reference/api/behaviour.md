# Behaviour API

API reference for SPADE_LLM behaviour classes.

## LLMBehaviour

Core behaviour that handles LLM interaction loop.

### Constructor

```python
LLMBehaviour(
    llm_provider: LLMProvider,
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
    interaction_memory: Optional[AgentInteractionMemory] = None,
    output_schema: Optional[Type[BaseModel]] = None,
    soft_timeout: Optional[float] = None,
    hard_timeout: Optional[float] = None,
    max_tool_iterations: int = 20,
    concurrent_conversations: bool = True,
    parallel_tool_calls: bool = True,
    hooks: Optional[List[AgentHooks]] = None,
    conversation_store: Optional[ConversationStore] = None,
    max_conversations: Optional[int] = None,
    interrupt_to: Optional[str] = None,
    on_interrupt: Optional[Callable[[PendingInterrupt], None]] = None,
    stream: bool = False,
    stream_interval: float = 0.2
)
```

**Parameters:**

- `llm_provider` - LLM provider instance
- `reply_to` - Fixed reply destination (optional)
- `routing_function` - Custom routing function
- `context_manager` - Context manager instance
- `termination_markers` - Conversation end markers
- `max_interactions_per_conversation` - Interaction limit
- `on_conversation_end` - End callback
- `tools` - Available tools
- `input_guardrails` / `output_guardrails` / `on_guardrail_trigger` - [Guardrails](../../guides/guardrails.md) (see `LLMAgent`)
- `interaction_memory` - `AgentInteractionMemory` instance for agent-to-agent memory
- `output_schema` - Optional Pydantic `BaseModel` class for [structured output](../../guides/structured-output.md)
- `soft_timeout` / `hard_timeout` - Time limits for processing a message (see `LLMAgent`)
- `max_tool_iterations` - LLM turns with tool calls per message before a final answer is forced
- `concurrent_conversations` - Process each message in its own task (one at a time per conversation)
- `parallel_tool_calls` - Run the tool calls of one LLM turn concurrently
- `hooks`, `conversation_store`, `max_conversations`, `interrupt_to`, `on_interrupt`, `stream`, `stream_interval` - Same as in `LLMAgent`

### Methods

#### register_tool(tool: LLMTool)

Register a tool with the behaviour.

```python
tool = LLMTool(name="func", description="desc", parameters={}, func=my_func)
behaviour.register_tool(tool)
```

#### get_tools() -> List[LLMTool]

Get registered tools.

```python
tools = behaviour.get_tools()
```

#### reset_conversation(conversation_id: str) -> bool

Reset conversation state.

```python
success = behaviour.reset_conversation("user1_session")
```

#### get_conversation_state(conversation_id: str) -> Optional[Dict[str, Any]]

Get conversation state.

```python
state = behaviour.get_conversation_state("user1_session")
```

#### wait_pending()

Wait until every message received so far has been processed (useful in tests and for
a graceful shutdown). When the behaviour ends, the messages still in progress are cancelled.

```python
await behaviour.wait_pending()
```

### Processing Loop

The behaviour automatically:

1. Receives XMPP messages (each one is processed in its own task; messages of the same conversation in order)
2. Updates conversation context
3. Calls LLM provider
4. Executes requested tools (concurrently when the LLM asks for several in one turn)
5. If `output_schema` is set with tools, handles the two-phase structured output pattern (see [Structured Output guide](../../guides/structured-output.md))
6. Routes responses

### Conversation States

```python
class ConversationState:
    ACTIVE = "active"
    COMPLETED = "completed"
    ERROR = "error"
    TIMEOUT = "timeout"
    MAX_INTERACTIONS_REACHED = "max_interactions_reached"
    INTERRUPTED = "interrupted"  # waiting for the answer to an interrupt
    HANDED_OFF = "handed_off"  # transferred to another agent (handoff)
```

### Requests to other agents

`await behaviour.ask_agent(to, body, conversation_id=None, timeout=120.0)` sends
a message to another agent and returns its answer, received without polling
(see [Agent as a tool](../../guides/multi-agent.md#agent-as-a-tool)). The
requests waiting for an answer are in `behaviour.requests`.

### Example

```python
from spade_llm.behaviour import LLMBehaviour
from spade_llm.context import ContextManager

context = ContextManager(system_prompt="You are helpful")
behaviour = LLMBehaviour(
    llm_provider=provider,
    context_manager=context,
    termination_markers=["DONE", "END"],
    max_interactions_per_conversation=10
)

# Used internally by LLMAgent
agent.add_behaviour(behaviour)
```

## Internal Architecture

`LLMBehaviour` orchestrates the processing of each message and delegates the work to
four components, each in its own module of `spade_llm.behaviour`:

| Attribute | Class | Responsibility |
|---|---|---|
| `behaviour.conversations` | `conversations.ConversationManager` | State, per-conversation data and usage of each conversation; one lock per conversation; loading and saving in the `ConversationStore`; the `max_conversations` limit |
| `behaviour.model` | `model_client.ModelClient` | Each LLM call: `before_model`/`after_model` hooks, the `chat` span, streaming and usage |
| `behaviour.tool_runner` | `tool_runner.ToolRunner` | The tool calls of each LLM turn (concurrently): `before_tool`/`after_tool` hooks, the `execute_tool` span, approvals and resumes |
| `behaviour.interrupts` | `interrupts.InterruptManager` | The conversations waiting for an answer: questions, saving them in the store and accepting the answers |

The settings of the components can still be read and changed on the behaviour
(`behaviour.provider`, `behaviour.hooks`, `behaviour.parallel_tool_calls`,
`behaviour.conversation_store`...).

### Message Processing Flow

```python
async def run(self):
    """Main processing loop."""
    msg = await self.receive(timeout=10)
    if not msg:
        return

    conversation_id = generate_conversation_id(msg)
    # Each message in its own task; a lock per conversation keeps its messages in order
    asyncio.create_task(self._handle_message(msg, conversation_id))
```

For each message the behaviour checks the limits of the conversation, applies the input
guardrails, adds the message to the context and runs the tool loop: it calls the LLM
(`behaviour.model`) and runs the tools it asks for (`behaviour.tool_runner`) until the LLM
gives an answer, or a final answer is forced (`max_tool_iterations`, `soft_timeout`). Then
it runs the `after_agent` hooks and the output guardrails and sends the answer.

### Conversation Lifecycle

```python
behaviour.get_conversation_state("user1_session")   # {"state": "active", "interaction_count": 3, ...}
behaviour.reset_conversation("user1_session")       # start it again, beyond its limits
behaviour.forget_conversation("user1_session")      # remove it from memory
```

When a conversation ends (termination marker, limit, timeout or error) its state changes
and `on_conversation_end(conversation_id, reason)` is called. After a termination marker or
the limit of interactions, the next messages of the conversation are ignored (until
`reset_conversation()`); after a timeout or an error, the next message goes on with the
conversation.

## Advanced Usage

### Custom Behaviour

```python
class CustomLLMBehaviour(LLMBehaviour):
    async def run(self):
        """Custom processing logic."""
        # Pre-processing
        await self.custom_preprocessing()

        # Standard processing
        await super().run()

        # Post-processing
        await self.custom_postprocessing()

    async def custom_preprocessing(self):
        """Custom preprocessing."""
        pass

    async def custom_postprocessing(self):
        """Custom postprocessing."""
        pass
```

### Direct Usage

```python
# Rarely used directly - usually through LLMAgent
from spade.agent import Agent
from spade.template import Template

class MyAgent(Agent):
    async def setup(self):
        behaviour = LLMBehaviour(llm_provider=provider)
        template = Template()
        self.add_behaviour(behaviour, template)
```

## Error Handling

The behaviour handles various error conditions:

- **Provider Errors**: LLM service failures
- **Tool Errors**: Tool execution failures
- **Timeout Errors**: Response timeouts
- **Conversation Limits**: Max interaction limits

Errors do not stop the behaviour: the sender receives a short error message, the
conversation ends with the state `error` and the details are logged. The next message of the
conversation goes on with it (the tool calls that did not finish get an error as result).

## RetrievalBehaviour

Behaviour for handling document retrieval queries in [RetrievalAgent](agent.md#retrievalagent). This specialized behaviour extends `CyclicBehaviour` to continuously process incoming retrieval requests.

### Constructor

```python
RetrievalBehaviour(
    retriever: BaseRetriever,
    reply_to: Optional[str] = None,
    default_k: int = 4,
    on_retrieval_complete: Optional[Callable[[str, List[Any]], None]] = None
)
```

**Parameters:**
- `retriever` - Retriever instance for document retrieval
- `reply_to` - JID to send responses to. If None, replies to the original sender
- `default_k` - Default number of documents to retrieve (default: 4)
- `on_retrieval_complete` - Callback function when retrieval completes (receives query and results)

## Best Practices

- Let `LLMAgent` manage behaviour lifecycle
- Use appropriate termination markers
- Set reasonable interaction limits
- Handle conversation end events
- Monitor conversation states
- Use appropriate k values based on use case

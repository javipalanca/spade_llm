# Agent API

API reference for SPADE_LLM agent classes.

## LLMAgent

Main agent class that extends SPADE Agent with LLM capabilities.

### Constructor

```python
LLMAgent(
    jid: str,
    password: str,
    provider: LLMProvider,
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
    stream_interval: float = 0.2,
    description: Optional[str] = None,
    skills: Optional[List[str]] = None,
    directory: bool = False,
    verify_security: bool = False,
    **kwargs  # other arguments of spade.agent.Agent, e.g. port
)
```

**Parameters:**

- `jid` - Jabber ID for the agent
- `password` - Agent password
- `provider` - LLM provider instance
- `reply_to` - Optional fixed reply destination
- `routing_function` - Custom routing function
- `system_prompt` - System instructions for LLM
- `context_management` - Strategy that controls how much history is sent to the LLM; see [Context Management](../../guides/context-management.md)
- `mcp_servers` - MCP servers whose tools the agent can use; see [MCP](../../guides/mcp.md)
- `tools` - List of available tools
- `termination_markers` - Conversation end markers
- `max_interactions_per_conversation` - Conversation length limit
- `on_conversation_end` - Callback when conversation ends
- `input_guardrails` / `output_guardrails` - Filters for incoming messages and LLM answers; see [Guardrails](../../guides/guardrails.md)
- `on_guardrail_trigger` - Callback when a guardrail blocks or modifies content
- `interaction_memory` - Memory of the agent's conversations: `True`, or `(True, "/custom/path")`; see [Memory](../../guides/memory.md)
- `agent_base_memory` - Long-term memory of the agent: `True`, or `(True, "/custom/path")`; see [Memory](../../guides/memory.md)
- `output_schema` - Optional Pydantic `BaseModel` class for [structured output](../../guides/structured-output.md). The agent will generate responses conforming to this schema.
- `soft_timeout` - Seconds after which the tool loop stops and the LLM answers with what it has
- `hard_timeout` - Seconds after which the processing of a message is cancelled
- `max_tool_iterations` - LLM turns with tool calls per message before a final answer is forced
- `concurrent_conversations` - Process different conversations at the same time (messages of one conversation stay in order); see [Concurrent Conversations](../../guides/conversations.md#concurrent-conversations)
- `parallel_tool_calls` - Run the tool calls of one LLM turn concurrently
- `hooks` - Callbacks around each message, LLM call and tool call; see [Hooks](../../guides/hooks.md)
- `conversation_store` - Saves the conversations so they survive a restart; see [Persistence](../../guides/persistence.md)
- `max_conversations` - Maximum number of conversations kept in memory (least recently used ones are removed, and reloaded from the store when needed)
- `interrupt_to` - JID that answers the [interrupts and tool approvals](../../guides/human-in-the-loop.md#interrupts) (by default, the sender of the message)
- `on_interrupt` - Callback called when a conversation is paused by an interrupt
- `stream` - Send the text of the answers while it is generated; see [Streaming](../../guides/streaming.md)
- `stream_interval` - Seconds of text in each stream message
- `description` - What the agent does, in its [card](../../guides/multi-agent.md#directory-and-discovery)
- `skills` - Keywords of what the agent can do, in its card
- `directory` - Publish the card in the [directory of agents](../../guides/multi-agent.md#directory-and-discovery) when the agent starts, and remove it when it stops
- `verify_security` - Enable SSL verification
- `**kwargs` - Other arguments of `spade.agent.Agent` (e.g. `port`)

### Methods

#### add_tool(tool: LLMTool)

Add a tool to the agent.

```python
tool = LLMTool(name="function", description="desc", parameters={}, func=my_func)
agent.add_tool(tool)
```

#### get_tools() -> List[LLMTool]

Get all registered tools.

```python
tools = agent.get_tools()
print(f"Agent has {len(tools)} tools")
```

#### reset_conversation(conversation_id: str) -> bool

Reset conversation limits.

```python
success = agent.reset_conversation("user1_session")
```

#### add_hook(hook)

Add a [hook](../../guides/hooks.md) to the agent.

#### get_usage(conversation_id: Optional[str] = None) -> Usage

LLM calls, tokens and cost of a conversation, or of all of them; see [Observability](../../guides/observability.md).

#### get_pending_interrupts(conversation_id: Optional[str] = None) -> List[PendingInterrupt]

The questions waiting for an answer.

#### forget_conversation(conversation_id: str)

Remove a conversation from memory (it stays in the conversation store).

#### ask_agent(to: str, body: str, timeout: Optional[float] = 120.0, thread: Optional[str] = None) -> Optional[str]

Send a message to another agent and wait for its answer (`None` if it does not
arrive in time); see [Agent as a tool](../../guides/multi-agent.md#agent-as-a-tool).

```python
answer = await agent.ask_agent("translator@localhost", "Hola, mundo")
```

#### find_agents(query: Optional[str] = None, skill: Optional[str] = None) -> List[AgentCard]

The agents of the [directory](../../guides/multi-agent.md#directory-and-discovery) whose card matches a search.

#### card() -> AgentCard / publish_card() -> bool

The card of the agent, and its publication in the directory.

#### get_conversation_state(conversation_id: str) -> Optional[Dict[str, Any]]

Get conversation state information.

```python
state = agent.get_conversation_state("user1_session")
if state:
    print(f"Interactions: {state['interaction_count']}")
```

### Example

```python
from spade_llm import LLMAgent, LLMProvider

provider = LLMProvider(model="gpt-5-nano")

agent = LLMAgent(
    jid="assistant@example.com",
    password="password",
    provider=provider,
    system_prompt="You are a helpful assistant",
    max_interactions_per_conversation=10
)

await agent.start()
```

## ChatAgent

Interactive chat agent for human-computer communication.

### Constructor

```python
ChatAgent(
    jid: str,
    password: str,
    target_agent_jid: str,
    display_callback: Optional[Callable[[str, str], None]] = None,
    on_message_sent: Optional[Callable[[str, str], None]] = None,
    on_message_received: Optional[Callable[[str, str], None]] = None,
    on_stream_chunk: Optional[Callable[[str, str], None]] = None,
    verbose: bool = False,
    thread: Optional[str] = None,
    verify_security: bool = False,
    **kwargs  # other arguments of spade.agent.Agent, e.g. port
)
```

**Parameters:**

- `target_agent_jid` - JID of agent to communicate with
- `display_callback` - Custom response display function
- `on_message_sent` - Callback after sending message
- `on_message_received` - Callback after receiving response
- `on_stream_chunk` - Callback with each piece of a [streamed](../../guides/streaming.md) answer (by default it is printed)
- `verbose` - Enable detailed logging
- `thread` - The conversation of the session (by default a new one): all the messages
  of the session belong to it, so the target agent remembers the whole session

When the target agent asks a question ([interrupts and tool approvals](../../guides/human-in-the-loop.md#interrupts)),
`pending_question` is set and the next message of the user is sent as the answer.

### Methods

#### send_message(message: str)

Send message to target agent.

```python
chat_agent.send_message("Hello, how are you?")
```

#### send_message_async(message: str)

Send message asynchronously.

```python
await chat_agent.send_message_async("Hello!")
```

#### ask(message: str, timeout: Optional[float] = 120.0) -> Optional[str]

Send a message and return the answer (or the question of the target agent), or
`None` if it did not arrive in time.

```python
answer = await chat_agent.ask("What is the capital of France?")
```

#### new_conversation(thread: Optional[str] = None) -> str

Start a new conversation with the target agent.

#### wait_for_response(timeout: float = 120.0) -> bool

Wait for response from target agent.

```python
received = await chat_agent.wait_for_response(timeout=30.0)
```

#### run_interactive()

Start interactive chat session.

```python
await chat_agent.run_interactive()  # Starts interactive chat
```

### Example

```python
from spade_llm import ChatAgent

def display_response(message: str, sender: str):
    print(f"Response: {message}")

chat_agent = ChatAgent(
    jid="human@example.com",
    password="password",
    target_agent_jid="assistant@example.com",
    display_callback=display_response
)

await chat_agent.start()
await chat_agent.run_interactive()  # Interactive chat
await chat_agent.stop()
```

## CoordinatorAgent

An `LLMAgent` whose LLM delegates the parts of a task to its subagents and
combines their answers. See the [Coordinator Agent guide](../../guides/coordinator-agent.md)
and the [Multi-agent API](multiagent.md#coordinator).

### Constructor

```python
CoordinatorAgent(
    jid: str,
    password: str,
    subagent_ids: Optional[List[str]] = None,
    coordination_session: Optional[str] = None,  # deprecated and ignored
    routing_function: Optional[RoutingFunction] = None,
    subagent_response_timeout: Optional[float] = 120.0,
    discover_subagents: bool = False,
    **kwargs  # arguments of LLMAgent (provider, system_prompt...)
)
```

**Parameters (in addition to `LLMAgent`):**

- `subagent_ids` - JIDs of the subagents (required unless `discover_subagents=True`)
- `subagent_response_timeout` - Seconds to wait for the answer of a subagent (`None` waits forever)
- `discover_subagents` - The agents of the directory of agents are subagents too

### Coordination Tools

| Tool | Purpose |
|------|---------|
| `send_to_agent(agent_id, message)` | Send a task to one subagent and wait for its answer |
| `send_to_agents_parallel(tasks)` | Send tasks to several subagents at once and wait for all the answers |
| `list_subagents()` | The subagents, what they do and their status (`idle`, `working`, `timeout`) |
| `complete_task()` | Optional: the answer of the coordinator goes to the user anyway |

### Example

```python
from spade_llm import CoordinatorAgent

coordinator = CoordinatorAgent(
    "coordinator@localhost",
    "secret",
    provider=provider,
    subagent_ids=["researcher@localhost", "writer@localhost"],
)
await coordinator.start()
```

## Agent Lifecycle

### Starting Agents

```python
await agent.start()  # Initialize and connect
```

### Stopping Agents

```python
await agent.stop()  # Cleanup and disconnect (also closes the agent's MCP connections)
```

### Running with SPADE

```python
import spade

async def main():
    agent = LLMAgent(...)
    await agent.start()
    # Agent runs until stopped
    await agent.stop()

if __name__ == "__main__":
    spade.run(main())
```

## RetrievalAgent

Specialized agent for document retrieval operations. **Compatible with traditional SPADE agents**, not only LLM-based agents.

### Constructor

```python
RetrievalAgent(
    jid: str,
    password: str,
    retriever: BaseRetriever,
    reply_to: Optional[str] = None,
    default_k: int = 4,
    on_retrieval_complete: Optional[Callable[[str, List[Any]], None]] = None,
    verify_security: bool = False
)
```

**Parameters:**

- `jid` - Jabber ID for the agent
- `password` - Agent password
- `retriever` - Retriever instance (e.g., VectorStoreRetriever)
- `reply_to` - JID to send responses to. If None, replies to the original sender
- `default_k` - Default number of documents to retrieve (default: 4)
- `on_retrieval_complete` - Callback function when retrieval completes (receives query and results)
- `verify_security` - Enable SSL verification

### Methods

#### update_retriever(new_retriever: BaseRetriever) -> None

Update the retriever used by this agent.

```python
agent.update_retriever(new_retriever)
```

#### set_default_k(k: int) -> None

Set the default number of documents to retrieve.

```python
agent.set_default_k(10)
```

#### get_retrieval_stats() -> Dict[str, Any]

Get retrieval statistics for this agent.

```python
stats = agent.get_retrieval_stats()
print(f"Total queries: {stats['total_queries']}")
print(f"Successful: {stats['successful_retrievals']}")
print(f"Average time: {stats['average_retrieval_time']}")
```

### Query Format

Send retrieval queries via XMPP messages. Supports both simple string queries and JSON queries with parameters:

**Simple string query:**
```python
from spade.message import Message

# From any SPADE agent (traditional or LLM-based)
msg = Message(to="retrieval@localhost")
msg.body = "How do I configure agents?"
msg.set_metadata("message_type", "retrieval")
await some_agent.send(msg)
```

**JSON query with parameters:**
```python
import json
from spade.message import Message

msg = Message(to="retrieval@localhost")
msg.body = json.dumps({
    "query": "agent configuration",
    "k": 10,
    "search_type": "similarity",  # or "mmr"
    "filters": {"source": "docs"}
})
msg.set_metadata("message_type", "retrieval")
await some_agent.send(msg)
```

### Response Format

RetrievalAgent responds with retrieved documents in the message body:

```python
# Response message body contains JSON:
{
    "documents": [
        {
            "content": "Document text...",
            "metadata": {"source": "file.txt"}
        },
        {
            "content": "Another document...",
            "metadata": {"source": "file2.txt"}
        }
    ]
}
```

**Response metadata headers** (for observability):
- `message_type`: "retrieval_response"
- `query`: Original query string
- `num_results`: Number of results returned
- `retrieval_time`: Time taken in seconds

**Error responses** have `message_type`: "retrieval_error" and contain:
```python
{
    "error": "Error message description",
    "query": "original query"
}
```

### Example

```python
from spade_llm import RetrievalAgent
from spade_llm.rag import Chroma, VectorStoreRetriever
from spade_llm.providers import LLMProvider

provider = LLMProvider(model="ollama/nomic-embed-text")
vector_store = Chroma(
    collection_name="docs",
    embedding_fn=provider.get_embeddings
)
await vector_store.initialize()

retriever = VectorStoreRetriever(vector_store=vector_store)

retrieval_agent = RetrievalAgent(
    jid="retrieval@localhost",
    password="password",
    retriever=retriever
)

await retrieval_agent.start()
```

### Integration with LLM Agents

Check `RetrievalTool` example on [its API reference](tools.md#retrievaltool).

## Error Handling

```python
try:
    await agent.start()
except ConnectionError:
    print("Failed to connect to XMPP server")
except ValueError:
    print("Invalid configuration")
```

## Best Practices

- Always call `start()` before using agents
- Use `stop()` for proper cleanup
- Handle connection errors gracefully
- Set appropriate conversation limits
- Use callbacks for monitoring
- RetrievalAgent works with any SPADE agent (traditional or LLM-based)

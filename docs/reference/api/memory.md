# Memory API

API reference for SPADE_LLM's dual memory system supporting both interaction memory and agent base memory.

## AgentInteractionMemory

Manages conversation-specific memory with JSON-based storage.

### Constructor

```python
AgentInteractionMemory(
    agent_id: str,
    memory_path: Optional[str] = None
)
```

**Parameters:**
- `agent_id` (str): Unique identifier for the agent
- `memory_path` (str, optional): Custom memory storage directory path (default: `SPADE_LLM_MEMORY_PATH`, or `spade_llm/data/agent_memory`)

**Example:**

```python
from spade_llm.memory import AgentInteractionMemory

# Default storage location
memory = AgentInteractionMemory("agent@example.com")

# Custom storage location
memory = AgentInteractionMemory(
    agent_id="agent@example.com",
    memory_path="/custom/memory/path"
)
```

### Methods

#### add_information()

```python
def add_information(
    self,
    conversation_id: str,
    information: str
) -> str
```

Add information to conversation memory.

**Parameters:**
- `conversation_id` (str): Unique conversation identifier
- `information` (str): Information to store

**Returns:**
- `str`: Confirmation message

**Example:**

```python
memory.add_information(
    "user1_session",
    "User prefers JSON responses over XML"
)
```

#### get_information()

```python
def get_information(
    self,
    conversation_id: str
) -> List[str]
```

Get stored information for a conversation.

**Parameters:**
- `conversation_id` (str): Conversation identifier

**Returns:**
- `List[str]`: List of stored information strings

**Example:**

```python
info_list = memory.get_information("user1_session")
# Returns: ["User prefers JSON responses", "API token: abc123"]
```

#### get_context_summary()

```python
def get_context_summary(
    self,
    conversation_id: str
) -> Optional[str]
```

Get formatted summary of conversation memory.

**Parameters:**
- `conversation_id` (str): Conversation identifier

**Returns:**
- `Optional[str]`: Formatted summary string or None if no memory

**Example:**

```python
summary = memory.get_context_summary("user1_session")
# Returns: "Previous interactions:\n- User prefers JSON responses\n- API token: abc123"
```

#### clear_conversation()

```python
def clear_conversation(
    self,
    conversation_id: str
) -> bool
```

Clear memory for a specific conversation.

**Parameters:**
- `conversation_id` (str): Conversation identifier

**Returns:**
- `bool`: True if successful, False otherwise

**Example:**

```python
success = memory.clear_conversation("user1_session")
```

#### get_all_interactions()

```python
def get_all_interactions(self) -> Dict
```

Get all stored information, by conversation ID.

**Returns:**
- `Dict`: `{conversation_id: [{"content": ..., "timestamp": ...}, ...]}`

**Example:**

```python
conversations = list(memory.get_all_interactions())
# Returns: ["user1_session", "user2_session", "api_session"]
```

## AgentBaseMemory

Manages long-term agent memory with SQLite backend and categorized storage. Supports both persistent file-based and temporary in-memory storage modes.

### Constructor

```python
AgentBaseMemory(
    agent_id: str,
    memory_path: Optional[str] = None,
    backend: Optional[MemoryBackend] = None
)
```

**Parameters:**
- `agent_id` (str): Unique identifier for the agent
- `memory_path` (str, optional): Directory of the SQLite database (default: `SPADE_LLM_MEMORY_PATH`, or `spade_llm/data/agent_memory`). The file is `<agent_id>_base_memory.db`. `":memory:"` keeps the database in RAM (lost when the process ends)
- `backend` (MemoryBackend, optional): Custom memory backend implementation (`memory_path` is then ignored)

**Example:**

```python
from spade_llm.memory import AgentBaseMemory

# Default SQLite backend (persistent)
memory = AgentBaseMemory("agent@example.com")

# Custom memory path (persistent)
memory = AgentBaseMemory(
    agent_id="agent@example.com",
    memory_path="/custom/memory/path"
)

# In-memory storage (temporary)
memory = AgentBaseMemory(
    agent_id="agent@example.com",
    memory_path=":memory:"
)
```

### Async Methods

The backend is initialized automatically on the first call.

#### store_memory()

```python
async def store_memory(
    self,
    category: str,
    content: str,
    context: Optional[str] = None,
    confidence: float = 1.0
) -> str
```

Store information in long-term memory.

**Parameters:**
- `category` (str): Memory category (`fact`, `pattern`, `preference`, `capability`); other values raise `ValueError`
- `content` (str): Information content to store
- `context` (str, optional): Additional context information
- `confidence` (float, optional): Confidence score (0.0 to 1.0, otherwise `ValueError`), defaults to 1.0

**Returns:**
- `str`: Unique memory identifier

**Example:**

```python
memory_id = await memory.store_memory(
    category="fact",
    content="API endpoint requires authentication header",
    context="API integration discussion",
    confidence=0.9
)
```

#### search_memories()

```python
async def search_memories(
    self,
    query: str,
    limit: int = 10
) -> List[MemoryEntry]
```

Search through stored memories.

**Parameters:**
- `query` (str): Search query string
- `limit` (int, optional): Maximum number of results, defaults to 10

**Returns:**
- `List[MemoryEntry]`: List of matching memory entries

**Example:**

```python
results = await memory.search_memories(
    query="API authentication",
    limit=5
)
```

#### get_memories_by_category()

```python
async def get_memories_by_category(
    self,
    category: str,
    limit: int = 50
) -> List[MemoryEntry]
```

Get memories by category.

**Parameters:**
- `category` (str): Memory category to retrieve
- `limit` (int, optional): Maximum number of results, defaults to 50

**Returns:**
- `List[MemoryEntry]`: List of memory entries in category

**Example:**

```python
facts = await memory.get_memories_by_category("fact", limit=20)
```

#### get_recent_memories()

```python
async def get_recent_memories(
    self,
    limit: int = 10
) -> List[MemoryEntry]
```

Get most recently accessed memories.

**Parameters:**
- `limit` (int, optional): Maximum number of results, defaults to 10

**Returns:**
- `List[MemoryEntry]`: List of recent memory entries

**Example:**

```python
recent = await memory.get_recent_memories(limit=5)
```

#### delete_memory()

```python
async def delete_memory(
    self,
    memory_id: str
) -> bool
```

Delete a memory entry.

**Parameters:**
- `memory_id` (str): Memory identifier to delete

**Returns:**
- `bool`: True if successful, False otherwise

**Example:**

```python
success = await memory.delete_memory("mem_123")
```

#### get_memory_stats()

```python
async def get_memory_stats(self) -> Dict[str, Any]
```

Get memory usage statistics.

**Returns:**
- `Dict[str, Any]`: Statistics dictionary

**Example:**

```python
stats = await memory.get_memory_stats()
# Returns: {
#     "total_memories": 150,
#     "category_counts": {"fact": 50, "pattern": 30, "preference": 40, "capability": 30},
#     "oldest_memory": "2025-01-01 00:00:00",
#     "newest_memory": "2025-01-10 12:00:00"
# }
```

#### cleanup()

```python
async def cleanup(self) -> None
```

Clean up memory backend resources.

**Example:**

```python
await memory.cleanup()
```

## MemoryEntry

Data structure representing a memory entry.

### Structure

```python
@dataclass
class MemoryEntry:
    agent_id: str
    category: str
    content: str
    context: Optional[str] = None
    confidence: float = 1.0
    id: Optional[str] = None              # a UUID by default
    created_at: Optional[datetime] = None  # now by default
    last_accessed: Optional[datetime] = None  # now by default
    access_count: int = 0
```

**Fields:**
- `id` (str): Unique memory identifier
- `agent_id` (str): Agent that owns this memory
- `category` (str): Memory category
- `content` (str): Memory content
- `context` (str, optional): Additional context
- `confidence` (float): Confidence score (0.0 to 1.0)
- `created_at` (datetime): Creation timestamp
- `last_accessed` (datetime): Last access timestamp
- `access_count` (int): Number of times accessed

### Example

```python
memory_entry = MemoryEntry(
    id="mem_123",
    agent_id="agent@example.com",
    category="fact",
    content="API requires authentication header",
    context="API integration discussion",
    confidence=0.9,
    created_at=datetime.now(),
    last_accessed=datetime.now(),
    access_count=3
)
```

## Memory Tools

When a memory is enabled in `LLMAgent`, its tools are registered automatically.

### Interaction Memory Tool

`AgentMemoryTool` (`from spade_llm.memory import AgentMemoryTool`) gives the LLM one tool:

| Tool | Parameters | What it does |
|------|------------|--------------|
| `remember_interaction_info` | `information` (string, required) | Stores a piece of information about the current conversation (APIs, preferences, capabilities of the other agent...) |

### Agent Base Memory Tools

`create_base_memory_tools(base_memory)` returns three tools:

| Tool | Parameters | What it does |
|------|------------|--------------|
| `store_memory` | `category` (`fact` \| `pattern` \| `preference` \| `capability`, required), `content` (string, required), `context` (string), `confidence` (number 0-1, default 1.0) | Stores a long-term memory |
| `search_memories` | `query` (string, required), `limit` (integer 1-20, default 10) | Searches the memories by content |
| `list_memories` | `category` (`fact` \| `pattern` \| `preference` \| `capability`, required), `limit` (integer 1-50, default 20) | Lists the memories of a category |

```python
from spade_llm.memory import AgentBaseMemory, create_base_memory_tools

base_memory = AgentBaseMemory("agent@example.com")
tools = create_base_memory_tools(base_memory)  # [store_memory, search_memories, list_memories]
```

## Memory Backends

### MemoryBackend (Abstract Base Class)

Interface of the storage used by `AgentBaseMemory` (`from spade_llm.memory.backends import MemoryBackend`):

```python
class MemoryBackend(ABC):
    async def initialize(self) -> None: ...
    async def store_memory(self, entry: MemoryEntry) -> str: ...
    async def get_memories_by_category(self, agent_id: str, category: str, limit: int = 50) -> List[MemoryEntry]: ...
    async def search_memories(self, agent_id: str, query: str, limit: int = 10) -> List[MemoryEntry]: ...
    async def get_recent_memories(self, agent_id: str, limit: int = 10) -> List[MemoryEntry]: ...
    async def update_access(self, memory_id: str) -> None: ...
    async def delete_memory(self, memory_id: str) -> bool: ...
    async def get_memory_stats(self, agent_id: str) -> dict: ...
    async def cleanup(self) -> None: ...
```

### SQLiteMemoryBackend

SQLite implementation of the memory backend (uses `aiosqlite`). It is the default backend of
`AgentBaseMemory`.

```python
from spade_llm.memory import AgentBaseMemory
from spade_llm.memory.backends import SQLiteMemoryBackend

# File database
backend = SQLiteMemoryBackend("/path/to/memory.db")

# In-memory database (lost when the process ends)
backend = SQLiteMemoryBackend(":memory:")

memory = AgentBaseMemory("agent@example.com", backend=backend)
```

## Storage Formats

### Interaction Memory Storage

**File Path**: `{memory_path}/{safe_agent_id}_interactions.json` (`@` and `/` of the JID are replaced by `_`)

**JSON Structure:**
```json
{
    "agent_id": "agent@example.com",
    "interactions": {
        "conversation_id": [
            {
                "content": "User prefers JSON responses",
                "timestamp": "2025-01-10T10:30:00.000000"
            }
        ]
    }
}
```

### Agent Base Memory Storage

**File Path**: `{memory_path}/{safe_agent_id}_base_memory.db`

**SQLite Schema:**
```sql
CREATE TABLE agent_memories (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    context TEXT,
    confidence REAL DEFAULT 1.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    access_count INTEGER DEFAULT 0
);

CREATE INDEX idx_agent_category ON agent_memories(agent_id, category);
CREATE INDEX idx_agent_recent ON agent_memories(agent_id, last_accessed DESC);
CREATE INDEX idx_agent_content ON agent_memories(agent_id, content);
```

## LLMAgent Integration

### Configuration Parameters

- `interaction_memory: Union[bool, Tuple[bool, str]] = False`
- `agent_base_memory: Union[bool, Tuple[bool, str]] = False`

`True` uses the directory of the `SPADE_LLM_MEMORY_PATH` environment variable, or else
`spade_llm/data/agent_memory` (relative to the working directory); `(True, "/custom/path")`
uses another one. `agent_base_memory=(True, ":memory:")` keeps the base memory in RAM.

```python
from spade_llm import LLMAgent

# Default directory
agent = LLMAgent(
    jid="agent@example.com",
    password="password",
    provider=provider,
    interaction_memory=True,
    agent_base_memory=True
)

# Custom directories
agent = LLMAgent(
    jid="agent@example.com",
    password="password",
    provider=provider,
    interaction_memory=(True, "/custom/interaction/path"),
    agent_base_memory=(True, "/custom/base/path")
)
```

The memories are available as `agent.interaction_memory` and `agent.agent_base_memory`
(`None` when disabled).

## Example Usage

### Complete Integration Example

```python
import spade

from spade_llm import LLMAgent, LLMProvider


async def main():
    provider = LLMProvider(model="gpt-5-nano", api_key="your-api-key")

    agent = LLMAgent(
        jid="memory_agent@localhost",
        password="password",
        provider=provider,
        interaction_memory=True,
        agent_base_memory=True,
        system_prompt="""You are an assistant with dual memory capabilities.

        Use remember_interaction_info for conversation-specific information.
        Use store_memory, search_memories, and list_memories for long-term learning.
        """,
    )

    # Direct memory operations
    agent.interaction_memory.add_information("conv_1", "User prefers JSON")
    print(agent.interaction_memory.get_context_summary("conv_1"))

    base_memory = agent.agent_base_memory
    await base_memory.store_memory(
        category="fact",
        content="API requires authentication",
        context="API integration",
    )
    results = await base_memory.search_memories("API")
    print(f"Found {len(results)} relevant memories")
    print(await base_memory.get_memory_stats())

    await agent.start()
    # ... the agent uses its memory tools during conversations ...
    await agent.stop()
    await base_memory.cleanup()


if __name__ == "__main__":
    spade.run(main())
```

## Performance Considerations

### Memory Usage

- **Interaction Memory**: Minimal memory overhead, JSON-based storage
- **Agent Base Memory**: SQLite database with indexes on category, recency and content

### Storage Limits

- **File System**: Consider disk space for database growth
- **Query Performance**: Content search uses `LIKE`; keep queries specific

### Optimization Tips

1. **Use appropriate memory types** for different use cases
2. **Limit search results** to avoid performance issues
3. **Delete old or unused memories** with `delete_memory()`
4. **Monitor database size** with `get_memory_stats()`

## Error Handling

`store_memory()` raises `ValueError` for an unknown category or a confidence outside
0.0-1.0. The memory tools catch errors and return them to the LLM as text. Database errors
of the SQLite backend are logged.

```python
try:
    await memory.store_memory("opinion", "content")
except ValueError as e:
    print(f"Invalid memory: {e}")
```

<div align="center">
  <img src="docs/assets/images/spade_llm_logo.png" alt="SPADE-LLM Logo" width="200"/>
</div>

<div align="center">



[![PyPI Version](https://img.shields.io/pypi/v/spade-llm)](https://pypi.org/project/spade-llm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/spade-llm?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/spade-llm)
[![Coverage Status](https://coveralls.io/repos/github/javipalanca/spade_llm/badge.svg?branch=main)](https://coveralls.io/github/javipalanca/spade_llm?branch=main)
![Python Version](https://img.shields.io/badge/python-3.11%20to%203.14-orange?logo=python&logoColor=green)
[![Build Status](https://img.shields.io/github/actions/workflow/status/javipalanca/spade_llm/python-app.yml?label=build)](https://github.com/javipalanca/spade_llm/actions)
[![Docs Status](https://img.shields.io/github/actions/workflow/status/javipalanca/spade_llm/docs.yml?label=docs)](https://github.com/javipalanca/spade_llm/actions/workflows/docs.yml)

[**Documentation**](https://spadeagents.eu/docs/spade_llm/) | [**Quick Start**](https://spadeagents.eu/docs/spade_llm/getting-started/quickstart/) | [**Examples**](https://spadeagents.eu/docs/spade_llm/reference/examples/) | [**API Reference**](https://spadeagents.eu/docs/spade_llm/reference/)

</div>

# SPADE-LLM: Large Language Model Integration for Multi-Agent Systems

**SPADE-LLM** is a Python framework that extends [SPADE](https://spadeagents.eu) multi-agent platform with Large Language Model capabilities. Build AI agents powered by OpenAI GPT, Ollama, LM Studio, and other LLM providers for multi-agent systems, with communication via XMPP for distributed AI applications.

**Keywords**: SPADE, LLM, large language models, multi-agent systems, AI agents, OpenAI, GPT, Ollama, chatbot framework, distributed AI, Python AI, agent communication, XMPP agents, AI collaboration

## Table of Contents

- [SPADE-LLM: Large Language Model Integration for Multi-Agent Systems](#spade-llm-large-language-model-integration-for-multi-agent-systems)
  - [Table of Contents](#table-of-contents)
  - [Key Features](#key-features)
  - [Installation instructions](#installation-instructions)
    - [Requirements](#requirements)
    - [Install](#install)
  - [Built-in XMPP Server](#built-in-xmpp-server)
    - [Start the Server](#start-the-server)
  - [Quick Start](#quick-start)
    - [Step 1: Start the Built-in XMPP Server](#step-1-start-the-built-in-xmpp-server)
    - [Step 2: Create and Run Your LLM Agent](#step-2-create-and-run-your-llm-agent)
  - [Examples](#examples)
    - [Multi-Provider Support](#multi-provider-support)
    - [Tools and Function Calling](#tools-and-function-calling)
    - [Durable, observable, streaming agents](#durable-observable-streaming-agents)
    - [Structured Outputs](#structured-outputs)
    - [RAG (Retrieval-Augmented Generation)](#rag-retrieval-augmented-generation)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [License](#license)

## Key Features


- **Built-in XMPP Server** - No external server setup needed! Start agents with one command
- **Multi-LLM Provider Support** - Integrate OpenAI models, Ollama local models, LM Studio and more via LiteLLM
- **RAG System** - Retrieval-Augmented Generation with document loading, text splitting, and vector store retrieval (ChromaDB)
- **Structured Outputs** - Type-safe LLM responses using Pydantic models; define the schema, get back structured data
- **Workflows** - Fixed steps with a shared state (`Sequential`, `Parallel`, `Loop`, `Route`) of agents, Python functions and human approvals, saved after each step and resumed after a restart; a `WorkflowAgent` serves them as one more agent
- **Multi-agent patterns** - Agents as tools of an LLM, coordinators that split a task among subagents, handoffs and swarms, and a directory of agent cards in XMPP PubSub to discover agents at run time
- **Tools from Python functions** - `@tool` builds the schema from type hints and docstrings and validates the arguments; parallel and async execution, LangChain tools, MCP
- **Hooks** - Callbacks before and after each message, LLM call and tool call: logging, caching, policies, budgets
- **Human-in-the-Loop and approvals** - Tools that ask a person or need approval pause the conversation until the answer arrives, even after a restart
- **Durable conversations** - Conversations saved in SQLite or Redis survive restarts; memory limits for many conversations
- **Streaming** - Answers are shown while the LLM writes them
- **Observability** - Tokens and cost per conversation; OpenTelemetry GenAI traces that follow the messages across agents and machines
- **Testable without an LLM** - `ScriptedProvider` for tests and examples that run in CI
- **Smart Context Management** - Multi-conversation support, automatic cleanup, sliding window, token-aware context
- **Persistent Memory** - Agent-based memory, conversation threading, long-term state persistence across sessions
- **Intelligent Message Routing** - Conditional routing based on LLM responses, dynamic agent selection
- **Content Safety Guardrails** - Input/output filtering, keyword blocking, content moderation, safety controls
- **MCP Integration** - Model Context Protocol server support for external tools and services, and SPADE agents served as an MCP server (`spade-llm mcp-serve`) for Claude Desktop, IDEs and other MCP clients
- **A2A bridge** - SPADE agents served as A2A agents, and remote A2A agents (ADK, LangGraph, CrewAI...) used as tools or as one more agent in XMPP, with the official `a2a-sdk` (`spade_llm[a2a]`)
- **Expert web interface** - Human experts answer the agents' questions from the browser
<!-- --8<-- [start:setup_instructions] -->
## Installation instructions

### Requirements

- Python 3.11 to 3.14
- SPADE 4.2+ (installed automatically)
- (recommended) `uv` [installation](https://docs.astral.sh/uv/getting-started/installation/) for environment management

### Install

```bash
# Install with uv (recommended)
uv pip install spade_llm

# Or install with pip
pip install spade_llm

# If working on a project with uv
uv add spade_llm
```

For optional features:

```bash
# RAG support with ChromaDB
pip install spade_llm[chroma]   # or: uv add spade_llm --extra chroma

# LangChain tool integration
pip install spade_llm[langchain]   # or: uv add spade_llm --extra langchain
```
<!-- --8<-- [end:setup_instructions] -->

## Built-in XMPP Server

SPADE 4+ includes a built-in XMPP server, eliminating the need for external server setup. This is a major advantage over other multi-agent frameworks like AutoGen or Swarm that require complex infrastructure configuration.

### Start the Server

```bash
# Start SPADE's built-in XMPP server
spade run
```

The server automatically handles:
- Agent registration and authentication
- Message routing between agents
- Connection management
- Domain resolution

Agents automatically connect to the built-in server when using standard SPADE agent configuration.

## Quick Start

Get started with SPADE-LLM in just 2 steps:

### Step 1: Start the Built-in XMPP Server

```bash
# Terminal 1: Start SPADE's built-in server
spade run
```

### Step 2: Create and Run Your LLM Agent

```python
# your_agent.py
import spade
from spade_llm import LLMAgent, LLMProvider

async def main():
    provider = LLMProvider(
        model="gpt-5-nano",
        api_key="your-api-key",
    )

    agent = LLMAgent(
        jid="assistant@localhost",  # Connects to built-in server
        password="password",
        provider=provider,
        system_prompt="You are a helpful assistant"
    )

    await agent.start()

if __name__ == "__main__":
    spade.run(main())
```

```bash
# Terminal 2: Run your agent
python your_agent.py
```


## Examples

### Multi-Provider Support

```python
# OpenAI
provider = LLMProvider(model="gpt-5-nano", api_key="key")

# Ollama (local)
provider = LLMProvider(model="ollama/llama3.1:8b")

# Any OpenAI-compatible API (LM Studio, vLLM, etc.)
provider = LLMProvider(model="openai/local-model", base_url="http://localhost:1234/v1")
```

### Tools and Function Calling

```python
from spade_llm import LLMAgent, tool

@tool
async def get_weather(city: str) -> str:
    """Get the weather of a city."""
    return f"Weather in {city}: 22°C, sunny"

@tool(requires_approval=True)   # a person approves each call
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email."""
    ...

agent = LLMAgent(
    jid="assistant@localhost",  # Uses built-in server
    password="password",
    provider=provider,
    tools=[get_weather, send_email],
)
```

### Durable, observable, streaming agents

```python
from spade_llm import LLMAgent, SQLiteConversationStore

agent = LLMAgent(
    jid="assistant@localhost",
    password="password",
    provider=provider,
    hooks=[MyHooks()],                     # an AgentHooks subclass: before/after model and tools
    conversation_store=SQLiteConversationStore("agent.db"),  # survive restarts
    stream=True,                           # stream the answers
)
print(agent.get_usage())   # tokens and cost; OpenTelemetry traces if installed
```

More in the [step-by-step examples](examples/README.md), which run without an LLM or a server.

### Structured Outputs

```python
from pydantic import BaseModel
from spade_llm import LLMAgent, LLMProvider

class WeatherReport(BaseModel):
    city: str
    temperature: float
    conditions: str

provider = LLMProvider(model="gpt-5-nano", api_key="key")
agent = LLMAgent(
    jid="weather@localhost",
    password="password",
    provider=provider,
    system_prompt="Extract weather information",
    output_schema=WeatherReport,
)
```

### RAG (Retrieval-Augmented Generation)

```python
from spade_llm import LLMProvider, RetrievalAgent
from spade_llm.rag import Chroma, DirectoryLoader, RecursiveCharacterTextSplitter, VectorStoreRetriever

# Load, split, and index documents
loader = DirectoryLoader("./docs")
splitter = RecursiveCharacterTextSplitter(chunk_size=500)
docs = splitter.split_documents(await loader.load())

embeddings = LLMProvider(model="text-embedding-3-small", api_key="key")
store = Chroma(collection_name="my_docs", embedding_fn=embeddings.get_embeddings)
await store.initialize()
await store.add_documents(docs)

# An agent that answers queries with the most relevant chunks
agent = RetrievalAgent(
    jid="rag@localhost",
    password="password",
    retriever=VectorStoreRetriever(vector_store=store),
)
```

## Documentation

- **[Installation](https://spadeagents.eu/docs/spade_llm/getting-started/installation/)** - Setup and requirements
- **[Quick Start](https://spadeagents.eu/docs/spade_llm/getting-started/quickstart/)** - Basic usage examples
- **[Providers](https://spadeagents.eu/docs/spade_llm/guides/providers/)** - LLM provider configuration
- **[Tools](https://spadeagents.eu/docs/spade_llm/guides/tools-system/)** - Function calling system
- **[RAG](https://spadeagents.eu/docs/spade_llm/guides/rag-system/)** - Retrieval-Augmented Generation
- **[Structured Outputs](https://spadeagents.eu/docs/spade_llm/guides/structured-output/)** - Type-safe LLM responses
- **[Guardrails](https://spadeagents.eu/docs/spade_llm/guides/guardrails/)** - Content filtering and safety
- **[API Reference](https://spadeagents.eu/docs/spade_llm/reference/)** - Complete API documentation

## Contributing

See [Contributing Guide](https://spadeagents.eu/docs/spade_llm/contributing/).

## License

MIT License

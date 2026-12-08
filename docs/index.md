---
title: Home
description: Complete documentation for SPADE-LLM, a Python framework for integrating Large Language Models into multi-agent systems. OpenAI GPT, Ollama, LM Studio support for AI agents and chatbots.
keywords: SPADE-LLM, multi-agent systems, large language models, OpenAI, GPT, Ollama, Python AI framework, chatbot development, distributed AI, agent communication
---

<div class="hero-section">
  <h1 class="hero-title">SPADE-LLM</h1>
  <p class="hero-subtitle">
    Build distributed based-XMPP multi-agent systems powered by Large Language Models. Extends SPADE multi-agent platform with many LLM providers for distributed AI applications, intelligent chatbots, and collaborative agent systems.
  </p>
  <div class="hero-buttons">
    <a href="getting-started/quickstart/" class="hero-button">
      🚀 Quick Start
    </a>
    <a href="getting-started/installation/" class="hero-button">
      📦 Installation
    </a>
    <a href="https://github.com/javipalanca/spade_llm" class="hero-button" target="_blank">
      📂 GitHub
    </a>
  </div>
</div>

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  "name": "SPADE-LLM",
  "description": "Python framework for Large Language Model integration in multi-agent systems",
  "url": "https://spadeagents.eu/docs/spade_llm/",
  "applicationCategory": "DeveloperApplication",
  "operatingSystem": "Cross-platform",
  "programmingLanguage": "Python",
  "license": "https://opensource.org/licenses/MIT",
  "downloadUrl": "https://pypi.org/project/spade-llm/",
  "codeRepository": "https://github.com/javipalanca/spade_llm",
  "author": {
    "@type": "Person",
    "name": "Javier Palanca Cámara"
  },
  "keywords": ["SPADE", "LLM", "multi-agent", "OpenAI", "GPT", "Ollama", "AI", "chatbot", "Python"],
  "softwareVersion": "latest",
  "requirements": "Python 3.11 to 3.14",
  "featureList": [
    "Multi-LLM Provider Support",
    "Advanced Tool System",
    "Context Management",
    "Memory Extensions",
    "Message Routing",
    "Content Safety Guardrails",
    "MCP Integration",
    "Human-in-the-Loop",
    "RAG System",
    "Structured Outputs",
    "Multi-Agent Patterns",
    "A2A Protocol Bridge",
    "Deterministic Workflows"
  ]
}
</script>

## Key Features

<div class="feature-grid">
  <div class="feature-card">
    <div class="feature-icon">🔧</div>
    <h3>Built-in XMPP Server</h3>
    <p>No external server setup required with SPADE 4.0+. Get started instantly with zero configuration.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🧠</div>
    <h3>Multi-Provider Support</h3>
    <p>140+ providers via LiteLLM. Switch providers seamlessly.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">⚡</div>
    <h3>Tools from Python Functions</h3>
    <p><code>@tool</code> builds the schema from type hints and docstrings and validates the arguments. Parallel calls, LangChain and MCP tools.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🪝</div>
    <h3>Hooks</h3>
    <p>Callbacks before and after each message, LLM call and tool call: logging, caching, policies and budgets.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🙋</div>
    <h3>Human-in-the-Loop</h3>
    <p>Tools that ask a person or need approval pause the conversation until the answer arrives, even after a restart.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">💾</div>
    <h3>Durable Conversations</h3>
    <p>Conversations saved in SQLite or Redis survive restarts. Answers can be streamed while the LLM writes them.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🔭</div>
    <h3>Observability</h3>
    <p>Tokens and cost per conversation, and OpenTelemetry GenAI traces that follow the messages across agents and machines.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🎯</div>
    <h3>Context Management</h3>
    <p>Multi-conversation support with automatic cleanup and intelligent context window management.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🛡️</div>
    <h3>Guardrails System</h3>
    <p>Content filtering and safety controls for input/output with customizable rules and policies.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🌐</div>
    <h3>MCP and A2A</h3>
    <p>MCP servers as tools of the agents, SPADE agents as an MCP server for Claude Desktop and IDEs, and a bridge with A2A agents of other frameworks.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🧩</div>
    <h3>Multi-Agent Patterns</h3>
    <p>Agents as tools, coordinators that split tasks among subagents, handoffs and swarms, and agent discovery through XMPP PubSub.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">🔀</div>
    <h3>Workflows</h3>
    <p>Fixed steps with a shared state: sequential, parallel, loops and routes of agents, functions and human approvals, saved after each step and resumed after a restart.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">📚</div>
    <h3>RAG<br>System</h3>
    <p>Ground agent responses in your own documents. Load, chunk, and retrieve relevant context for more accurate answers.</p>
  </div>

  <div class="feature-card">
    <div class="feature-icon">📐</div>
    <h3>Structured Outputs</h3>
    <p>Define a Pydantic model as the expected response format and get back strongly-typed structured data from any LLM.</p>
  </div>
</div>

## Architecture Overview

<div class="architecture-diagram">

```mermaid
graph LR
    A[LLMAgent] --> C[ContextManager]
    A --> D[LLMProvider]
    A --> E[LLMTool]
    A --> G[Guardrails]
    A --> M[Memory]
    A --> S[Structured Outputs]
    D --> F[LiteLLM]
    F --> R[Anthropic/OpenAI-Compatible/OpenRouter/...]
    G --> H[Input/Output Filtering]
    E --> I[Human-in-the-Loop]
    E --> J[MCP]
    E --> P[CustomTool/LangchainTool]
    E --> Q["RetrievalTool (for RAG)"]
    J --> K[STDIO]
    J --> L[HTTP Streaming]
    M --> N[Agent Memory]
    M --> O[Thread Memory]
```

</div>

## Quick Start

<div class="code-example">
  <div class="code-example-header">
    🐍 Basic Agent Setup
  </div>

```python
import spade
from spade_llm import LLMAgent, LLMProvider

async def main():
    # First, start SPADE's built-in server:
    # spade run

    provider = LLMProvider(
        model="gpt-5-nano",
        api_key="your-api-key",
    )

    agent = LLMAgent(
        jid="assistant@localhost",
        password="password",
        provider=provider,
        system_prompt="You are a helpful assistant"
    )

    await agent.start()

if __name__ == "__main__":
    spade.run(main())
```

</div>

<div style="text-align: center; margin: 2rem 0;">
  <span class="badge badge--success">Python 3.11–3.14</span>
  <span class="badge badge--info">MIT License</span>
  <span class="badge badge--warning">Beta Release</span>
</div>

## Documentation Structure

### Getting Started
- **[Installation](getting-started/installation.md)** - Setup and requirements
- **[Quick Start](getting-started/quickstart.md)** - Basic usage examples

### Core Guides
- **[Architecture](guides/architecture.md)** - SPADE_LLM general structure
- **[Providers](guides/providers.md)** - LLM provider configuration
- **[Tools System](guides/tools-system.md)** - Function calling capabilities
- **[Hooks](guides/hooks.md)** - Callbacks around messages, LLM calls and tool calls
- **[Human-in-the-Loop](guides/human-in-the-loop.md)** - Interrupts and tool approvals
- **[Persistence](guides/persistence.md)** - Conversations that survive restarts
- **[Streaming](guides/streaming.md)** - Answers shown while the LLM writes them
- **[Observability](guides/observability.md)** - Tokens, cost and distributed traces
- **[Memory System](guides/memory.md)** - Agent learning and conversation continuity
- **[Context Management](guides/context-management.md)** - Context control and message management
- **[Conversations](guides/conversations.md)** - Conversation lifecycle and management
- **[Guardrails](guides/guardrails.md)** - Content filtering and safety controls
- **[Message Routing](guides/routing.md)** - Conditional message routing
- **[RAG System](guides/rag-system.md)** - Retrieval-Augmented Generation for enhanced knowledge retrieval



### Reference
- **[API Reference](reference/index.md)** - Complete API documentation
- **[Examples](reference/examples.md)** - Working code examples

## Examples

The [examples directory](https://github.com/javipalanca/spade_llm/tree/main/examples) has a
[step-by-step series](reference/examples.md) (`01_hello.py` ... `17_workflow.py`) that runs
without an LLM or an XMPP server, and bigger showcases with real LLMs and services.


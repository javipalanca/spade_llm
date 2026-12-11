# SPADE-LLM examples

## Learn SPADE-LLM step by step

Each example is a complete SPADE program that starts its own XMPP server
(`embedded_xmpp_server=True`), so it runs with nothing else installed:

```bash
python examples/01_hello.py
```

By default they use a scripted LLM (`ScriptedProvider`) that gives the answers a real
model would give, so they also run without an API key (the CI runs all of them). To
run the same example with a real LLM, give a [LiteLLM model name](https://docs.litellm.ai/docs/providers)
with `--model`:

```bash
OPENAI_API_KEY=sk-... python examples/02_tools.py --model openai/gpt-4o-mini
python examples/02_tools.py --model ollama/llama3.2
```

`--base-url` is the URL of the API when it is not the default one of the provider
(Ollama in another machine, vLLM, an OpenAI-compatible server...):

```bash
python examples/02_tools.py --model ollama/llama3.2 --base-url http://gpu-server:11434
python examples/02_tools.py --model openai/my-model --base-url http://localhost:8000/v1
```

Each example says which LLM it uses when it starts. `SPADE_LLM_MODEL` and
`SPADE_LLM_BASE_URL` work as defaults for `--model` and `--base-url`. With a real LLM the answers are the model's own, so they
differ from the scripted ones (and from one run to the next).

| Example | What it shows |
|---|---|
| [01_hello.py](01_hello.py) | An `LLMAgent` and a `ChatAgent`; a session is one conversation, with memory |
| [02_tools.py](02_tools.py) | `@tool`: schemas from type hints and docstrings, validated arguments (also Pydantic models) |
| [03_structured_output.py](03_structured_output.py) | Answers that follow a Pydantic model (`output_schema`) |
| [04_persistence.py](04_persistence.py) | Conversations saved in SQLite that survive a restart of the agent |
| [05_hooks_and_guardrails.py](05_hooks_and_guardrails.py) | Hooks around the LLM and the tools (audit, cache, policy) and input guardrails |
| [06_human_in_the_loop.py](06_human_in_the_loop.py) | Tools that ask a person (`ctx.interrupt()`) or need approval (`requires_approval`) |
| [07_streaming.py](07_streaming.py) | The answer is shown while the LLM writes it (`stream=True`) |
| [08_multi_agent.py](08_multi_agent.py) | A pipeline of LLM agents with `reply_to` |
| [09_observability.py](09_observability.py) | Tokens and cost per agent, and one OpenTelemetry trace across agents |
| [10_distributed.py](10_distributed.py) | Agents in different processes or machines, through an XMPP server |
| [11_agent_as_tool.py](11_agent_as_tool.py) | Agents as tools of an LLM (`AgentTool`), asked at the same time; `ask_agent()` from code |
| [12_coordinator.py](12_coordinator.py) | A `CoordinatorAgent` that splits a task between a researcher and a writer |
| [13_handoff_swarm.py](13_handoff_swarm.py) | Handoffs (`HandoffTool`): agents pass the conversation to each other, and the user follows it |
| [14_directory.py](14_directory.py) | Agent cards in PubSub (`directory=True`), `find_agents()` and the discovery tools |
| [15_mcp_server.py](15_mcp_server.py) | SPADE agents as an MCP server through a gateway (`spade-llm mcp-serve`), used by an MCP client |
| [16_a2a.py](16_a2a.py) | The A2A bridge (`spade_llm[a2a]`): `A2AServer`, an A2A client, `A2AAgentTool` and `A2AProxyAgent` |
| [17_workflow.py](17_workflow.py) | A `WorkflowAgent`: `Sequential`, `Loop`, `Parallel`, `HumanStep` and `Route`, saved in SQLite and resumed after a restart |
| [18_web_inspector.py](18_web_inspector.py) | The LLM inspector of the web interface (SPADE 4.3+): LLM calls, tool calls, tokens and the questions waiting for an answer |

The examples need the ports 5222 and 5269 free: stop `spade run` (or any other
XMPP server) before running them.

## Showcases

[`showcases/`](showcases/) has bigger applications that use real LLMs and
services (OpenAI, Ollama, MCP servers, ChromaDB, LangChain, GitHub...): multi-agent
trip planning, a coordinator of agents, RAG, MCP tools, guardrails... They take the
same options as the examples (`--model`, `--base-url`) and also start their own
XMPP server, but they need a real LLM. `run.py` lists them and launches one:

```bash
python examples/showcases/run.py                     # list them and choose one
python examples/showcases/run.py guardrails --model openai/gpt-4o-mini
python examples/showcases/run.py 3 --model ollama/llama3.2 --base-url http://localhost:11434
```

The list says what else each one needs (extras such as `spade_llm[chroma]`, uv,
Node.js...), and `--help` gives its options. The RAG showcases also take
`--embedding-model`. A `.env` file (see [`.env.example`](../.env.example)) can hold
the API keys and the defaults `SPADE_LLM_MODEL`, `SPADE_LLM_BASE_URL` and
`SPADE_LLM_EMBEDDING_MODEL`.

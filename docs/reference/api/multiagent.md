# Multi-Agent API

See the [Multi-agent patterns guide](../../guides/multi-agent.md) and the
[Coordinator Agent guide](../../guides/coordinator-agent.md).

## Agents as tools and requests

::: spade_llm.multiagent.AgentTool

::: spade_llm.behaviour.LLMBehaviour.ask_agent

::: spade_llm.agent.LLMAgent.ask_agent

::: spade_llm.multiagent.RequestTracker

::: spade_llm.multiagent.ReplyReceiver

::: spade_llm.multiagent.send_request

::: spade_llm.multiagent.request_thread

## Handoffs

::: spade_llm.multiagent.HandoffTool

::: spade_llm.multiagent.Handoff

### Metadata of the messages of a handoff

| Metadata | In | Meaning |
|---|---|---|
| `handoff_from` | the transfer, forwarded messages and the answers of the new agent | The agent that transferred the conversation |
| `handoff_reply_to` | the transfer and forwarded messages | Who the answers go to (the user) |
| `handoff_history` | the transfer | The conversation so far (JSON: texts of the user and the assistant) |
| `handoff_note` | the transfer, if the LLM wrote one | What the next agent should know |

## Directory of agents

::: spade_llm.multiagent.AgentCard

::: spade_llm.multiagent.AgentDirectory

::: spade_llm.agent.LLMAgent.card

::: spade_llm.agent.LLMAgent.publish_card

::: spade_llm.agent.LLMAgent.find_agents

::: spade_llm.multiagent.discovery_tools

::: spade_llm.multiagent.FindAgentsTool

::: spade_llm.multiagent.AskAgentTool

## Coordinator

::: spade_llm.agent.CoordinatorAgent

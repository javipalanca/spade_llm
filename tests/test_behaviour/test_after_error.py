"""A conversation goes on after an error or a timeout (and stays ended after a termination marker)."""

import asyncio
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm.behaviour import LLMBehaviour
from spade_llm.behaviour.llm_behaviour import ConversationState
from spade_llm.providers.base_provider import BaseLLMProvider
from spade_llm.tools import LLMTool


def make_message(body: str, thread: str = "t1") -> Message:
    msg = Message(to="llm@localhost", sender="user@localhost", body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


class ScriptedErrors(BaseLLMProvider):
    """Gives the answers of a list in order; an exception in the list is raised instead."""

    def __init__(self, answers: List[Any]):
        self.answers = list(answers)
        self.prompts: List[List[Dict[str, Any]]] = []

    async def get_llm_response(self, context, tools=None, conversation_id=None, output_schema=None):
        self.prompts.append(context.get_prompt(conversation_id))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, dict):
            return answer
        return {"text": answer, "tool_calls": [], "structured": None}


async def send(behaviour: LLMBehaviour, body: str) -> None:
    behaviour.receive = AsyncMock(return_value=make_message(body))
    await behaviour.run()
    await behaviour.wait_pending()


def replies(behaviour: LLMBehaviour) -> List[str]:
    return [call.args[0].body for call in behaviour.send.call_args_list]


@pytest.mark.asyncio
async def test_the_next_message_goes_on_after_an_error():
    provider = ScriptedErrors([RuntimeError("LLM down"), "Hello again"])
    ended = []
    behaviour = LLMBehaviour(llm_provider=provider, on_conversation_end=lambda cid, reason: ended.append(reason))
    behaviour.send = AsyncMock()

    await send(behaviour, "Hi")
    assert behaviour.conversations.states["t1"]["state"] == ConversationState.ERROR
    assert ended == [ConversationState.ERROR]

    await send(behaviour, "Are you there?")

    assert replies(behaviour) == [
        "Error processing your message (RuntimeError). Please try again later.",
        "Hello again",
    ]
    conversation = behaviour.conversations.states["t1"]
    assert conversation["state"] == ConversationState.ACTIVE
    assert conversation["interaction_count"] == 2
    # The history keeps both messages of the user
    users = [m["content"] for m in provider.prompts[-1] if m["role"] == "user"]
    assert users == ["Hi", "Are you there?"]


@pytest.mark.asyncio
async def test_the_next_message_goes_on_after_a_timeout_in_a_tool():
    async def slow() -> str:
        await asyncio.sleep(10)
        return "never"

    tool = LLMTool(name="slow", description="A slow tool", parameters={"type": "object", "properties": {}}, func=slow)
    provider = ScriptedErrors(
        [{"text": None, "tool_calls": [{"id": "call_1", "name": "slow", "arguments": {}}], "structured": None}, "Done"]
    )
    behaviour = LLMBehaviour(llm_provider=provider, tools=[tool], hard_timeout=0.2)
    behaviour.send = AsyncMock()

    await send(behaviour, "Use the slow tool")
    assert behaviour.conversations.states["t1"]["state"] == ConversationState.TIMEOUT
    assert "timed out" in replies(behaviour)[0]

    await send(behaviour, "Never mind")

    assert replies(behaviour)[-1] == "Done"
    # The call that did not finish has a result, so the history is valid for the LLM
    prompt = provider.prompts[-1]
    tool_results = [m for m in prompt if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_results] == ["call_1"]
    assert "did not finish" in tool_results[0]["content"]


@pytest.mark.asyncio
async def test_a_conversation_ended_by_a_termination_marker_stays_ended():
    provider = ScriptedErrors(["Bye <END>", "unused"])
    behaviour = LLMBehaviour(llm_provider=provider, termination_markers=["<END>"])
    behaviour.send = AsyncMock()

    await send(behaviour, "Goodbye")
    await send(behaviour, "One more thing")

    assert behaviour.conversations.states["t1"]["state"] == ConversationState.COMPLETED
    assert len(provider.prompts) == 1

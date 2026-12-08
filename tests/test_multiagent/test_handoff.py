"""Handoff: an agent transfers a conversation to another agent, which answers the user."""

import json
from types import SimpleNamespace
from typing import List
from unittest.mock import AsyncMock

import pytest
from spade.message import Message

from spade_llm import ChatAgent, Handoff, HandoffTool, ScriptedProvider, tool, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.behaviour.conversations import ConversationState
from spade_llm.multiagent import HANDOFF_FROM, HANDOFF_HISTORY, HANDOFF_NOTE, HANDOFF_REPLY_TO
from spade_llm.multiagent.handoff import decode_history, encode_history, visible_history


def message(body: str, sender: str = "user@localhost", thread: str = "conv", **metadata) -> Message:
    msg = Message(to="agent@localhost", sender=sender, body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    for key, value in metadata.items():
        msg.set_metadata(key, value)
    return msg


def make_behaviour(provider, jid: str, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=provider, **kwargs)
    behaviour.agent = SimpleNamespace(jid=SimpleNamespace(bare=jid))
    behaviour.send = AsyncMock()
    return behaviour


async def deliver(behaviour: LLMBehaviour, *messages: Message) -> List[Message]:
    for msg in messages:
        behaviour.receive = AsyncMock(return_value=msg)
        await behaviour.run()
        await behaviour.wait_pending()
    return [call.args[0] for call in behaviour.send.call_args_list]


class TestHandoffTool:
    def test_name_and_parameters(self):
        tool_ = HandoffTool("billing@localhost", description="invoices")

        assert tool_.name == "transfer_to_billing"
        assert "invoices" in tool_.description
        assert tool_.parameters["required"] == []

    @pytest.mark.asyncio
    async def test_raises_a_handoff(self):
        with pytest.raises(Handoff) as raised:
            await HandoffTool("billing@localhost").execute(note="VIP")
        assert (raised.value.to, raised.value.note) == ("billing@localhost", "VIP")


class TestHistory:
    def test_visible_history_keeps_only_texts_of_user_and_assistant(self):
        messages = [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "42", "tool_call_id": "1"},
            {"role": "assistant", "content": "hello"},
        ]
        assert visible_history(messages) == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]

    def test_encode_and_decode(self):
        history = [{"role": "user", "content": "¿hola?"}]
        assert decode_history(encode_history(history)) == history
        assert decode_history(None) is None
        assert decode_history("not json") is None
        assert decode_history(json.dumps({"a": 1})) is None
        assert decode_history(json.dumps([{"role": "system", "content": "x"}, "y"])) == []


class TestTransfer:
    @pytest.mark.asyncio
    async def test_the_conversation_is_sent_to_the_other_agent(self):
        provider = ScriptedProvider(["How can I help?", tool_call("transfer_to_billing", note="wrong invoice")])
        ended = []
        triage = make_behaviour(
            provider,
            "triage@localhost",
            tools=[HandoffTool("billing@localhost")],
            on_conversation_end=lambda conversation, reason: ended.append(reason),
        )

        greeting, transfer = await deliver(triage, message("hello"), message("my invoice is wrong"))

        assert greeting.body == "How can I help?"
        assert (str(transfer.to), transfer.body, transfer.thread) == (
            "billing@localhost",
            "my invoice is wrong",
            "conv",
        )
        assert transfer.get_metadata(HANDOFF_FROM) == "triage@localhost"
        assert transfer.get_metadata(HANDOFF_REPLY_TO) == "user@localhost"
        assert transfer.get_metadata(HANDOFF_NOTE) == "wrong invoice"
        assert decode_history(transfer.get_metadata(HANDOFF_HISTORY)) == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "How can I help?"},
        ]
        state = triage.get_conversation_state("conv")
        assert state["state"] == ConversationState.HANDED_OFF
        assert state["handed_off_to"] == "billing@localhost"
        assert ended == [ConversationState.HANDED_OFF]
        # The tool call has its result in the history
        tool_results = [m["content"] for m in triage.context.get_conversation_history("conv") if m["role"] == "tool"]
        assert tool_results == ["Conversation transferred to billing@localhost."]

    @pytest.mark.asyncio
    async def test_a_tool_can_raise_handoff(self):
        @tool
        def escalate(reason: str) -> str:
            """Escalate to a human operator."""
            raise Handoff("operator@localhost", note=reason)

        triage = make_behaviour(
            ScriptedProvider([tool_call("escalate", reason="angry")]), "triage@localhost", tools=[escalate]
        )

        (transfer,) = await deliver(triage, message("I want a refund NOW"))

        assert str(transfer.to) == "operator@localhost"
        assert transfer.get_metadata(HANDOFF_NOTE) == "angry"

    @pytest.mark.asyncio
    async def test_the_next_messages_are_forwarded(self):
        triage = make_behaviour(
            ScriptedProvider([tool_call("transfer_to_billing")]),
            "triage@localhost",
            tools=[HandoffTool("billing@localhost")],
        )

        _, forwarded = await deliver(triage, message("invoice"), message("still there?"))

        assert (str(forwarded.to), forwarded.body, forwarded.thread) == ("billing@localhost", "still there?", "conv")
        assert forwarded.get_metadata(HANDOFF_REPLY_TO) == "user@localhost"
        assert forwarded.get_metadata(HANDOFF_HISTORY) is None

    @pytest.mark.asyncio
    async def test_messages_of_the_new_agent_are_not_sent_back(self):
        triage = make_behaviour(
            ScriptedProvider([tool_call("transfer_to_billing")]),
            "triage@localhost",
            tools=[HandoffTool("billing@localhost")],
        )

        sent = await deliver(triage, message("invoice"), message("oops", sender="billing@localhost/r"))

        assert len(sent) == 1

    @pytest.mark.asyncio
    async def test_only_the_first_handoff_of_a_turn_is_done(self):
        provider = ScriptedProvider([[tool_call("transfer_to_a"), tool_call("transfer_to_b")], "unused"])
        behaviour = make_behaviour(
            provider, "triage@localhost", tools=[HandoffTool("a@localhost"), HandoffTool("b@localhost")]
        )

        sent = await deliver(behaviour, message("go"))

        assert [str(m.to) for m in sent] == ["a@localhost"]
        results = [m["content"] for m in behaviour.context.get_conversation_history("conv") if m["role"] == "tool"]
        assert results[0] == "Conversation transferred to a@localhost."
        assert "already transferred" in results[1]


class TestTakeOver:
    def transfer(self, body="my invoice is wrong", history=None, note=None) -> Message:
        metadata = {
            HANDOFF_FROM: "triage@localhost",
            HANDOFF_REPLY_TO: "user@localhost",
            HANDOFF_HISTORY: encode_history(history or [{"role": "user", "content": "hello"}]),
        }
        if note:
            metadata[HANDOFF_NOTE] = note
        return message(body, sender="triage@localhost", **metadata)

    @pytest.mark.asyncio
    async def test_the_new_agent_gets_the_history_and_answers_the_user(self):
        seen = []

        def answer(messages, tools):
            seen.extend((m["role"], m["content"]) for m in messages if m["role"] != "system")
            return "I will fix your invoice"

        billing = make_behaviour(ScriptedProvider([], default=answer), "billing@localhost")

        (reply,) = await deliver(billing, self.transfer(note="VIP customer"))

        assert (str(reply.to), reply.body, reply.thread) == ("user@localhost", "I will fix your invoice", "conv")
        assert reply.get_metadata(HANDOFF_FROM) == "triage@localhost"
        assert reply.get_metadata(HANDOFF_REPLY_TO) is None
        assert seen[0] == ("user", "hello")
        assert seen[-1] == ("user", "my invoice is wrong")
        assert any(
            "VIP customer" in (content or "")
            for m in billing.context.get_conversation_history("conv")
            for content in [m.get("content")]
        )

    @pytest.mark.asyncio
    async def test_the_answers_of_the_next_messages_go_to_the_user(self):
        billing = make_behaviour(ScriptedProvider(["first", "second"]), "billing@localhost")

        sent = await deliver(billing, self.transfer(), message("thanks", sender="user@localhost/phone"))

        assert [(str(m.to), m.body) for m in sent] == [("user@localhost", "first"), ("user@localhost", "second")]

    @pytest.mark.asyncio
    async def test_error_replies_go_to_the_user(self):
        def down(messages, tools):
            raise RuntimeError("down")

        billing = make_behaviour(ScriptedProvider([], default=down), "billing@localhost")

        (reply,) = await deliver(billing, self.transfer())

        assert str(reply.to) == "user@localhost"
        assert reply.get_metadata(HANDOFF_HISTORY) is None
        assert "Error processing" in reply.body

    @pytest.mark.asyncio
    async def test_a_conversation_handed_back_goes_on(self):
        triage = make_behaviour(
            ScriptedProvider([tool_call("transfer_to_billing"), "Back with triage"]),
            "triage@localhost",
            tools=[HandoffTool("billing@localhost")],
        )
        await deliver(triage, message("invoice"))
        back = message(
            "it is not about billing",
            sender="billing@localhost",
            **{
                HANDOFF_FROM: "billing@localhost",
                HANDOFF_REPLY_TO: "user@localhost",
                HANDOFF_HISTORY: encode_history([{"role": "user", "content": "invoice"}]),
            },
        )

        sent = await deliver(triage, back)

        assert (str(sent[-1].to), sent[-1].body) == ("user@localhost", "Back with triage")
        assert triage.get_conversation_state("conv")["state"] == ConversationState.ACTIVE


class TestChatAgentFollowsHandoffs:
    def test_the_answer_of_the_new_agent_changes_the_target(self):
        chat = ChatAgent("user@localhost", "pwd", target_agent_jid="triage@localhost", display_callback=lambda *a: None)
        answer = Message(sender="billing@localhost/r", body="hi", thread=chat.thread)
        answer.set_metadata("message_type", "llm")
        answer.set_metadata(HANDOFF_FROM, "triage@localhost")

        chat._handle_incoming(answer)

        assert chat.target_agent_jid == "billing@localhost"

    def test_other_threads_do_not_change_the_target(self):
        chat = ChatAgent("user@localhost", "pwd", target_agent_jid="triage@localhost", display_callback=lambda *a: None)
        answer = Message(sender="billing@localhost", body="hi", thread="other")
        answer.set_metadata(HANDOFF_FROM, "triage@localhost")

        chat._handle_incoming(answer)

        assert chat.target_agent_jid == "triage@localhost"

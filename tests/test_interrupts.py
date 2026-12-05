"""Persistent interrupts: tools that ask a human and tool calls that need approval."""

from typing import List, Optional
from unittest.mock import AsyncMock

import pytest
from spade.message import Message
from spade.template import Template

from spade_llm import HumanInTheLoopTool, ScriptedProvider, ToolContext, tool, tool_call
from spade_llm.behaviour import LLMBehaviour
from spade_llm.behaviour.llm_behaviour import ConversationState, InterruptAnswerTemplate
from spade_llm.interrupts import is_approval
from spade_llm.persistence import InMemoryConversationStore

USER = "user@localhost"
BOSS = "boss@localhost"


def user_message(body: str, thread: str = "conv") -> Message:
    msg = Message(to="llm@localhost", sender=USER, body=body, thread=thread)
    msg.set_metadata("message_type", "llm")
    return msg


def answer(body: str, interrupt_id: str, sender: str = BOSS) -> Message:
    # A plain chat message in the thread of the question (no message_type)
    return Message(to="llm@localhost", sender=f"{sender}/web", body=body, thread=interrupt_id)


async def deliver(behaviour: LLMBehaviour, *messages: Message) -> None:
    for msg in messages:
        behaviour.receive = AsyncMock(return_value=msg)
        await behaviour.run()
    await behaviour.wait_pending()


def sent(behaviour: LLMBehaviour) -> List[Message]:
    return [call.args[0] for call in behaviour.send.call_args_list]


def make_behaviour(provider, store=None, **kwargs) -> LLMBehaviour:
    behaviour = LLMBehaviour(llm_provider=provider, conversation_store=store, **kwargs)
    behaviour.send = AsyncMock()
    return behaviour


transfers: List[float] = []


@tool
def transfer(amount: float, ctx: ToolContext) -> str:
    """Transfer money. Big transfers need the boss."""
    if amount > 1000:
        decision = ctx.interrupt(f"Approve a transfer of {amount}?", to=BOSS)
        if not is_approval(decision):
            return f"Transfer rejected: {decision}"
    transfers.append(amount)
    return f"Transferred {amount}"


@pytest.fixture(autouse=True)
def clear_transfers():
    transfers.clear()


def last_tool_result(provider: ScriptedProvider) -> Optional[str]:
    messages = provider.calls[-1]["messages"]
    return messages[-1]["content"] if messages[-1]["role"] == "tool" else None


class TestToolInterrupt:
    @pytest.mark.asyncio
    async def test_question_is_sent_and_the_conversation_waits(self):
        provider = ScriptedProvider([tool_call("transfer", amount=5000), "Done: transferred 5000"])
        behaviour = make_behaviour(provider, tools=[transfer])

        await deliver(behaviour, user_message("send 5000"))

        [question] = sent(behaviour)
        assert str(question.to) == BOSS
        assert question.get_metadata("message_type") == "interrupt"
        interrupt_id = question.thread
        assert question.get_metadata("interrupt_id") == interrupt_id
        assert question.body.startswith(f"[Query {interrupt_id}] Approve a transfer of 5000.0?")
        assert behaviour.get_conversation_state("conv")["state"] == ConversationState.INTERRUPTED
        [pending] = behaviour.get_pending_interrupts("conv")
        assert pending.tool_name == "transfer" and pending.to == BOSS
        assert transfers == []
        # Nothing waits in memory: no task in progress
        assert not behaviour._pending_tasks

    @pytest.mark.asyncio
    async def test_answer_resumes_the_conversation(self):
        provider = ScriptedProvider([tool_call("transfer", amount=5000), "Done: transferred 5000"])
        behaviour = make_behaviour(provider, tools=[transfer])
        await deliver(behaviour, user_message("send 5000"))
        interrupt_id = sent(behaviour)[0].thread

        assert behaviour.is_interrupt_answer(answer("yes", interrupt_id))
        await deliver(behaviour, answer("yes", interrupt_id))

        assert transfers == [5000.0]
        reply = sent(behaviour)[-1]
        assert reply.body == "Done: transferred 5000"
        # The reply goes to the user who asked, in the original conversation
        assert str(reply.to) == USER
        assert reply.thread == "conv"
        assert last_tool_result(provider) == "Transferred 5000.0"
        assert behaviour.get_conversation_state("conv")["state"] == ConversationState.ACTIVE
        assert behaviour.get_pending_interrupts() == []

    @pytest.mark.asyncio
    async def test_negative_answer(self):
        provider = ScriptedProvider([tool_call("transfer", amount=5000), "It was rejected"])
        behaviour = make_behaviour(provider, tools=[transfer])
        await deliver(behaviour, user_message("send 5000"))
        await deliver(behaviour, answer("no, too much", sent(behaviour)[0].thread))

        assert transfers == []
        assert last_tool_result(provider) == "Transfer rejected: no, too much"

    @pytest.mark.asyncio
    async def test_answers_from_someone_else_are_ignored(self):
        provider = ScriptedProvider([tool_call("transfer", amount=5000), "ok"])
        behaviour = make_behaviour(provider, tools=[transfer])
        await deliver(behaviour, user_message("send 5000"))
        interrupt_id = sent(behaviour)[0].thread

        await deliver(behaviour, answer("yes", interrupt_id, sender="intruder@localhost"))

        assert transfers == []
        assert len(behaviour.get_pending_interrupts()) == 1

    @pytest.mark.asyncio
    async def test_new_messages_wait_while_interrupted(self):
        provider = ScriptedProvider([tool_call("transfer", amount=5000), "ok"])
        behaviour = make_behaviour(provider, tools=[transfer])
        await deliver(behaviour, user_message("send 5000"))

        await deliver(behaviour, user_message("are you there?"))

        assert (
            sent(behaviour)[-1].body
            == f"This conversation is waiting for an answer from {BOSS}. Please try again later."
        )
        assert len(provider.calls) == 1
        history = behaviour.context.get_conversation_history("conv")
        assert "are you there?" not in [m["content"] for m in history]

    @pytest.mark.asyncio
    async def test_other_tool_calls_of_the_turn_are_kept(self):
        @tool
        def lookup(name: str) -> str:
            return f"{name}: ES12 3456"

        provider = ScriptedProvider(
            [
                [tool_call("lookup", {"name": "Ana"}, call_id="a"), tool_call("transfer", call_id="b", amount=2000)],
                "done",
            ]
        )
        behaviour = make_behaviour(provider, tools=[lookup, transfer])
        await deliver(behaviour, user_message("pay Ana"))
        history = behaviour.context.get_conversation_history("conv")
        assert [m.get("tool_call_id") for m in history if m["role"] == "tool"] == ["a"]

        await deliver(behaviour, answer("ok", sent(behaviour)[0].thread))

        history = behaviour.context.get_conversation_history("conv")
        assert [m.get("tool_call_id") for m in history if m["role"] == "tool"] == ["a", "b"]
        assert transfers == [2000.0]
        assert sent(behaviour)[-1].body == "done"

    @pytest.mark.asyncio
    async def test_default_recipient(self):
        @tool
        def ask(ctx: ToolContext) -> str:
            return ctx.interrupt("Which colour?")

        # Without interrupt_to, the sender of the message is asked
        behaviour = make_behaviour(ScriptedProvider([tool_call("ask")]), tools=[ask])
        await deliver(behaviour, user_message("paint it"))
        assert str(sent(behaviour)[0].to) == USER

        behaviour = make_behaviour(ScriptedProvider([tool_call("ask")]), tools=[ask], interrupt_to="admin@localhost")
        await deliver(behaviour, user_message("paint it"))
        assert str(sent(behaviour)[0].to) == "admin@localhost"

    @pytest.mark.asyncio
    async def test_on_interrupt_callback(self):
        seen = []
        provider = ScriptedProvider([tool_call("transfer", amount=5000)])
        behaviour = make_behaviour(provider, tools=[transfer], on_interrupt=seen.append)
        await deliver(behaviour, user_message("send 5000"))
        assert [p.tool_name for p in seen] == ["transfer"]


class TestApproval:
    @pytest.mark.asyncio
    async def test_tool_requiring_approval(self):
        deleted = []

        @tool(requires_approval=True)
        def delete_file(path: str) -> str:
            """Delete a file."""
            deleted.append(path)
            return f"{path} deleted"

        provider = ScriptedProvider([tool_call("delete_file", path="/tmp/x"), "Deleted"])
        behaviour = make_behaviour(provider, tools=[delete_file], interrupt_to=BOSS)
        await deliver(behaviour, user_message("delete /tmp/x"))

        [question] = sent(behaviour)
        assert str(question.to) == BOSS
        assert question.get_metadata("interrupt_kind") == "approval"
        assert 'delete_file with {"path": "/tmp/x"}' in question.body
        assert deleted == []

        await deliver(behaviour, answer("Yes, go ahead", question.thread))
        assert deleted == ["/tmp/x"]
        assert sent(behaviour)[-1].body == "Deleted"

    @pytest.mark.asyncio
    async def test_rejected_call_is_not_run(self):
        deleted = []

        @tool(requires_approval=True)
        def delete_file(path: str) -> str:
            deleted.append(path)
            return "deleted"

        provider = ScriptedProvider([tool_call("delete_file", path="/etc"), "Not deleted"])
        behaviour = make_behaviour(provider, tools=[delete_file], interrupt_to=BOSS)
        await deliver(behaviour, user_message("delete /etc"))
        await deliver(behaviour, answer("no way", sent(behaviour)[0].thread))

        assert deleted == []
        assert "rejected by a human" in last_tool_result(provider)
        assert sent(behaviour)[-1].body == "Not deleted"

    @pytest.mark.asyncio
    async def test_conditional_approval(self):
        @tool(requires_approval=lambda amount: amount > 100)
        def pay(amount: float) -> str:
            return f"paid {amount}"

        provider = ScriptedProvider([tool_call("pay", amount=10), "small paid"])
        behaviour = make_behaviour(provider, tools=[pay], interrupt_to=BOSS)
        await deliver(behaviour, user_message("pay 10"))
        assert [m.body for m in sent(behaviour)] == ["small paid"]


class TestAfterRestart:
    @pytest.mark.asyncio
    async def test_interrupt_survives_a_restart(self):
        store = InMemoryConversationStore(namespace="llm@localhost")
        provider = ScriptedProvider([tool_call("transfer", amount=5000)])
        first = make_behaviour(provider, store, tools=[transfer])
        await deliver(first, user_message("send 5000"))
        interrupt_id = sent(first)[0].thread

        # The agent restarts: new behaviour, nothing in memory
        provider = ScriptedProvider(["Done after the restart"])
        second = make_behaviour(provider, store, tools=[transfer])
        assert not second.is_interrupt_answer(answer("yes", interrupt_id))
        await second.restore_interrupts()
        assert second.is_interrupt_answer(answer("yes", interrupt_id))

        await deliver(second, answer("yes", interrupt_id))

        assert transfers == [5000.0]
        reply = sent(second)[-1]
        assert reply.body == "Done after the restart"
        assert str(reply.to) == USER
        assert await store.load_interrupts() == []
        assert (await store.load("conv"))["conversation"]["state"] == ConversationState.ACTIVE


class TestTemplate:
    @pytest.mark.asyncio
    async def test_agent_template_accepts_answers(self):
        provider = ScriptedProvider([tool_call("transfer", amount=5000)])
        behaviour = make_behaviour(provider, tools=[transfer])
        llm = Template()
        llm.set_metadata("message_type", "llm")
        template = llm | InterruptAnswerTemplate(behaviour)

        await deliver(behaviour, user_message("send 5000"))
        interrupt_id = sent(behaviour)[0].thread

        assert template.match(user_message("hello"))
        assert template.match(answer("yes", interrupt_id))
        assert not template.match(answer("yes", "unknown-thread"))


class TestHumanInTheLoopTool:
    @pytest.mark.asyncio
    async def test_persistent_mode_uses_an_interrupt(self):
        expert = HumanInTheLoopTool(human_expert_jid="expert@localhost", persistent=True)
        provider = ScriptedProvider(
            [tool_call("ask_human_expert", question="Capital of Mongolia?", context="geography"), "Ulaanbaatar"]
        )
        behaviour = make_behaviour(provider, tools=[expert])

        await deliver(behaviour, user_message("capital of Mongolia?"))
        [question] = sent(behaviour)
        assert str(question.to) == "expert@localhost"
        assert "Capital of Mongolia?" in question.body and "Context: geography" in question.body

        await deliver(behaviour, answer("Ulaanbaatar", question.thread, sender="expert@localhost"))
        assert last_tool_result(provider) == "Ulaanbaatar"
        assert sent(behaviour)[-1].body == "Ulaanbaatar"


class TestIsApproval:
    @pytest.mark.parametrize("text", ["yes", "Yes, go ahead", "OK.", "approve", "sí", "y", True])
    def test_approvals(self, text):
        assert is_approval(text)

    @pytest.mark.parametrize("text", ["no", "never", "", "maybe yes", False])
    def test_rejections(self, text):
        assert not is_approval(text)

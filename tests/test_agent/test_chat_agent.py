"""Tests for ChatAgent class."""

import asyncio
import math
from unittest.mock import AsyncMock, Mock, call, patch

import pytest
from spade.message import Message

from spade_llm.agent import ChatAgent
from spade_llm.agent.chat_agent import run_interactive_chat, safe_input


class TestChatAgentInitialization:
    """Test ChatAgent initialization."""

    def test_init_minimal(self):
        """Test initialization with minimal parameters."""
        agent = ChatAgent(jid="chat@localhost", password="password", target_agent_jid="target@localhost")

        assert agent.jid == "chat@localhost"
        assert agent.password == "password"
        assert agent.target_agent_jid == "target@localhost"
        assert agent.display_callback is None
        assert agent.on_message_sent is None
        assert agent.on_message_received is None
        assert agent.verbose is False
        assert agent.verify_security is False

    def test_init_full_parameters(self):
        """Test initialization with all parameters."""

        def display_callback(msg, sender):
            pass

        def on_sent(msg, recipient):
            pass

        def on_received(msg, sender):
            pass

        agent = ChatAgent(
            jid="chat@localhost",
            password="password",
            target_agent_jid="target@localhost",
            display_callback=display_callback,
            on_message_sent=on_sent,
            on_message_received=on_received,
            verbose=True,
            verify_security=True,
        )

        assert agent.display_callback == display_callback
        assert agent.on_message_sent == on_sent
        assert agent.on_message_received == on_received
        assert agent.verbose is True
        assert agent.verify_security is True


def make_agent(**kwargs) -> ChatAgent:
    return ChatAgent(jid="chat@localhost", password="password", target_agent_jid="target@localhost", **kwargs)


def incoming(body, message_type="llm", thread="conv", sender="target@localhost", **metadata) -> Message:
    msg = Message(to="chat@localhost", sender=sender, body=body, thread=thread)
    msg.set_metadata("message_type", message_type)
    for key, value in metadata.items():
        msg.set_metadata(key, value)
    return msg


class TestChatAgentSetup:
    """Test ChatAgent setup functionality."""

    @pytest.mark.asyncio
    async def test_setup(self):
        """The agent has a behaviour to send and another to receive."""
        agent = make_agent(verbose=True)

        with patch.object(agent, "add_behaviour") as mock_add_behaviour:
            await agent.setup()

        kinds = [type(c.args[0]) for c in mock_add_behaviour.call_args_list]
        assert kinds == [ChatAgent.SendBehaviour, ChatAgent.ReceiveBehaviour]

    def test_session_thread(self):
        """All the messages of a session belong to one conversation."""
        agent = make_agent()
        assert agent.thread.startswith("chat-")
        assert make_agent().thread != agent.thread
        assert make_agent(thread="mine").thread == "mine"

        old = agent.thread
        assert agent.new_conversation() != old
        assert agent.new_conversation("next") == "next" == agent.thread


class TestChatAgentSendBehaviour:
    """Test ChatAgent SendBehaviour."""

    @pytest.mark.asyncio
    async def test_send_behaviour_waits_for_a_message(self):
        """Without queued messages the behaviour waits (no polling)."""
        agent = make_agent()
        behaviour = agent.SendBehaviour()
        behaviour.set_agent(agent)
        behaviour.send = AsyncMock()

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(behaviour.run(), 0.05)
        behaviour.send.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_behaviour_with_message(self):
        """Queued messages are sent in the session thread."""
        agent = make_agent()
        behaviour = agent.SendBehaviour()
        behaviour.set_agent(agent)
        behaviour.send = AsyncMock()

        agent.send_message("Test message")
        assert agent.is_waiting_response()
        await behaviour.run()

        sent = behaviour.send.call_args[0][0]
        assert sent.to == "target@localhost"
        assert sent.body == "Test message"
        assert sent.thread == agent.thread
        assert sent.get_metadata("performative") == "request"
        assert sent.get_metadata("message_type") == "llm"

    @pytest.mark.asyncio
    async def test_send_behaviour_with_callback(self):
        """Test SendBehaviour with callback."""
        callback = Mock()
        agent = make_agent(on_message_sent=callback)
        behaviour = agent.SendBehaviour()
        behaviour.set_agent(agent)
        behaviour.send = AsyncMock()

        agent.send_message("Test message")
        await behaviour.run()

        callback.assert_called_once_with("Test message", "target@localhost")

    @pytest.mark.asyncio
    async def test_send_behaviour_verbose(self):
        """Test SendBehaviour in verbose mode."""
        agent = make_agent(verbose=True)
        behaviour = agent.SendBehaviour()
        behaviour.set_agent(agent)
        behaviour.send = AsyncMock()

        agent.send_message("Test message")
        with patch("spade_llm.agent.chat_agent.logger") as mock_logger:
            await behaviour.run()
        mock_logger.info.assert_called_once()


class TestChatAgentReceiveBehaviour:
    """Test ChatAgent ReceiveBehaviour."""

    @pytest.mark.asyncio
    async def test_receive_waits_without_timeout(self):
        agent = make_agent()
        behaviour = agent.ReceiveBehaviour()
        behaviour.set_agent(agent)
        behaviour.receive = AsyncMock(return_value=None)

        await behaviour.run()

        behaviour.receive.assert_called_once_with(timeout=math.inf)
        assert agent.last_response is None

    @pytest.mark.asyncio
    async def test_receive_behaviour_with_message_default_display(self):
        """Test ReceiveBehaviour with message and default display."""
        on_received = Mock()
        agent = make_agent(on_message_received=on_received)
        agent.send_message("question")
        behaviour = agent.ReceiveBehaviour()
        behaviour.set_agent(agent)
        behaviour.receive = AsyncMock(return_value=incoming("Test response"))

        with patch("builtins.print") as mock_print:
            await behaviour.run()

        mock_print.assert_called_once_with("\nResponse from target@localhost: 'Test response'")
        assert not agent.is_waiting_response()
        assert agent.last_response.body == "Test response"
        on_received.assert_called_once_with("Test response", "target@localhost")

    @pytest.mark.asyncio
    async def test_receive_behaviour_with_custom_display(self):
        """Test ReceiveBehaviour with custom display callback."""
        display = Mock()
        agent = make_agent(display_callback=display)
        behaviour = agent.ReceiveBehaviour()
        behaviour.set_agent(agent)
        behaviour.receive = AsyncMock(return_value=incoming("Test response"))

        with patch("builtins.print") as mock_print:
            await behaviour.run()

        display.assert_called_once_with("Test response", "target@localhost")
        mock_print.assert_not_called()


class TestChatAgentStreaming:
    @pytest.mark.asyncio
    async def test_stream_is_printed_as_it_arrives(self, capsys):
        agent = make_agent()
        agent.send_message("question")
        agent._handle_incoming(incoming("Hello ", "llm_stream", stream_id="s1", seq="0"))
        agent._handle_incoming(incoming("world", "llm_stream", stream_id="s1", seq="1"))
        assert agent.is_waiting_response()  # the answer has not finished

        agent._handle_incoming(incoming("Hello world", stream_id="s1"))

        assert capsys.readouterr().out == "\nResponse from target@localhost: Hello world\n"
        assert not agent.is_waiting_response()
        assert agent.last_response.body == "Hello world"

    @pytest.mark.asyncio
    async def test_final_text_is_shown_if_it_differs_from_the_stream(self, capsys):
        agent = make_agent()
        agent._handle_incoming(incoming("Draft", "llm_stream", stream_id="s1", seq="0"))
        agent._handle_incoming(incoming("Final", stream_id="s1"))
        assert capsys.readouterr().out.endswith("Response from target@localhost: 'Final'\n")

    @pytest.mark.asyncio
    async def test_stream_callback(self, capsys):
        chunks = Mock()
        display = Mock()
        agent = make_agent(on_stream_chunk=chunks, display_callback=display)
        agent._handle_incoming(incoming("Hel", "llm_stream", stream_id="s1", seq="0"))
        agent._handle_incoming(incoming("lo", "llm_stream", stream_id="s1", seq="1"))
        agent._handle_incoming(incoming("Hello", stream_id="s1"))

        assert chunks.call_args_list == [call("Hel", "target@localhost"), call("lo", "target@localhost")]
        display.assert_called_once_with("Hello", "target@localhost")
        assert capsys.readouterr().out == ""


class TestChatAgentQuestions:
    @pytest.mark.asyncio
    async def test_the_next_message_answers_a_question(self, capsys):
        agent = make_agent()
        agent.send = AsyncMock()
        agent.send_message("delete the file")
        agent._handle_incoming(
            incoming("[Query x] Approve?", "interrupt", thread="interrupt-1", sender="approver@localhost")
        )

        assert not agent.is_waiting_response()
        assert agent.pending_question == ("approver@localhost", "interrupt-1")
        assert "Question from approver@localhost: [Query x] Approve?" in capsys.readouterr().out

        await agent.send_message_async("yes")
        answer = agent.send.call_args[0][0]
        assert (str(answer.to), answer.thread, answer.body) == ("approver@localhost", "interrupt-1", "yes")
        assert agent.pending_question is None

        # The next messages go to the target agent again
        await agent.send_message_async("thanks")
        assert agent.send.call_args[0][0].thread == agent.thread


class TestChatAgentMessageSending:
    """Test ChatAgent message sending methods."""

    def test_send_message(self):
        """send_message queues the message and waits for a new response."""
        agent = make_agent()
        agent.send_message("Test message")
        assert agent._outbox.get_nowait() == "Test message"
        assert agent.is_waiting_response()

    @pytest.mark.asyncio
    async def test_send_message_async(self):
        """Test send_message_async method."""
        agent = make_agent(verbose=True)
        agent.send = AsyncMock()

        with patch("spade_llm.agent.chat_agent.logger") as mock_logger:
            await agent.send_message_async("Test message")

            agent.send.assert_called_once()
            sent_message = agent.send.call_args[0][0]
            assert sent_message.body == "Test message"
            assert sent_message.to == "target@localhost"
            assert sent_message.thread == agent.thread
            mock_logger.info.assert_called_once()

    @pytest.mark.asyncio
    async def test_send_message_async_with_callback(self):
        """Test send_message_async with callback."""
        callback = Mock()
        agent = make_agent(on_message_sent=callback)
        agent.send = AsyncMock()

        await agent.send_message_async("Test message")

        callback.assert_called_once_with("Test message", "target@localhost")

    @pytest.mark.asyncio
    async def test_ask(self):
        agent = make_agent(display_callback=Mock())

        async def reply(msg):
            asyncio.get_running_loop().call_soon(agent._handle_incoming, incoming(f"echo: {msg.body}"))

        agent.send = AsyncMock(side_effect=reply)
        assert await agent.ask("hi", timeout=1) == "echo: hi"

    @pytest.mark.asyncio
    async def test_ask_timeout(self):
        agent = make_agent()
        agent.send = AsyncMock()
        assert await agent.ask("hi", timeout=0.01) is None


class TestChatAgentResponseWaiting:
    """Test ChatAgent response waiting functionality."""

    @pytest.mark.asyncio
    async def test_wait_for_response_success(self):
        """wait_for_response returns when the response arrives."""
        agent = make_agent(display_callback=Mock())
        agent.send_message("question")
        asyncio.get_running_loop().call_later(0.01, agent._handle_incoming, incoming("answer"))

        assert await agent.wait_for_response(timeout=1.0) is True

    @pytest.mark.asyncio
    async def test_wait_for_response_timeout(self):
        """Test wait_for_response when timeout occurs."""
        agent = make_agent()
        agent.send_message("question")
        assert await agent.wait_for_response(timeout=0.01) is False

    def test_is_waiting_response(self):
        """Test is_waiting_response method."""
        agent = make_agent(display_callback=Mock())
        assert agent.is_waiting_response() is False
        agent.send_message("question")
        assert agent.is_waiting_response() is True
        agent._handle_incoming(incoming("answer"))
        assert agent.is_waiting_response() is False


class TestChatAgentInteractiveMode:
    """Test ChatAgent interactive mode."""

    @pytest.mark.asyncio
    async def test_run_interactive(self):
        """Test run_interactive method."""
        agent = ChatAgent(jid="chat@localhost", password="password", target_agent_jid="target@localhost")

        with patch("spade_llm.agent.chat_agent.run_interactive_chat") as mock_run:
            await agent.run_interactive(input_prompt="Custom> ", exit_command="quit", response_timeout=15.0)

            mock_run.assert_called_once_with(agent, input_prompt="Custom> ", exit_command="quit", response_timeout=15.0)


class TestSafeInputFunction:
    """Test safe_input utility function."""

    @pytest.mark.asyncio
    async def test_safe_input(self):
        """Test safe_input function."""
        with patch("asyncio.to_thread") as mock_to_thread:
            mock_to_thread.return_value = "user input"

            result = await safe_input("Enter text: ")

            assert result == "user input"
            mock_to_thread.assert_called_once_with(input, "Enter text: ")

    @pytest.mark.asyncio
    async def test_safe_input_default_prompt(self):
        """Test safe_input with default prompt."""
        with patch("asyncio.to_thread") as mock_to_thread:
            mock_to_thread.return_value = "user input"

            result = await safe_input()

            assert result == "user input"
            mock_to_thread.assert_called_once_with(input, "")


class TestRunInteractiveChatFunction:
    """Test run_interactive_chat utility function."""

    @pytest.mark.asyncio
    async def test_run_interactive_chat_exit_command(self):
        """Test run_interactive_chat with exit command."""
        mock_agent = Mock()
        mock_agent.send_message = Mock()
        mock_agent.wait_for_response = AsyncMock(return_value=True)

        with patch("spade_llm.agent.chat_agent.safe_input") as mock_input:
            with patch("builtins.print") as mock_print:
                # First call returns exit command
                mock_input.return_value = "exit"

                await run_interactive_chat(mock_agent)

                # Should print start message and end message
                print_calls = [call[0][0] for call in mock_print.call_args_list]
                assert any("Chat session started" in call for call in print_calls)
                assert any("Chat session ended" in call for call in print_calls)

                # Should not send any messages
                mock_agent.send_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_interactive_chat_normal_flow(self):
        """Test run_interactive_chat normal message flow."""
        mock_agent = Mock()
        mock_agent.send_message = Mock()
        mock_agent.wait_for_response = AsyncMock(return_value=True)

        with patch("spade_llm.agent.chat_agent.safe_input") as mock_input:
            with patch("builtins.print"):
                # First call returns message, second returns exit
                mock_input.side_effect = ["Hello", "exit"]

                await run_interactive_chat(mock_agent)

                # Should send the message
                mock_agent.send_message.assert_called_once_with("Hello")
                # Should wait for response
                mock_agent.wait_for_response.assert_called_once_with(120.0)

    @pytest.mark.asyncio
    async def test_run_interactive_chat_timeout(self):
        """Test run_interactive_chat with response timeout."""
        mock_agent = Mock()
        mock_agent.send_message = Mock()
        mock_agent.wait_for_response = AsyncMock(return_value=False)  # Timeout

        with patch("spade_llm.agent.chat_agent.safe_input") as mock_input:
            with patch("builtins.print") as mock_print:
                # First call returns message, second returns exit
                mock_input.side_effect = ["Hello", "exit"]

                await run_interactive_chat(mock_agent, response_timeout=5.0)

                # Should print timeout message
                print_calls = [call[0][0] for call in mock_print.call_args_list]
                assert any("Timeout waiting for response" in call for call in print_calls)

    @pytest.mark.asyncio
    async def test_run_interactive_chat_empty_message(self):
        """Test run_interactive_chat with empty message."""
        mock_agent = Mock()
        mock_agent.send_message = Mock()
        mock_agent.wait_for_response = AsyncMock(return_value=True)

        with patch("spade_llm.agent.chat_agent.safe_input") as mock_input:
            with patch("builtins.print"):
                # First call returns empty string, second returns exit
                mock_input.side_effect = ["", "exit"]

                await run_interactive_chat(mock_agent)

                # Should not send empty message
                mock_agent.send_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_interactive_chat_keyboard_interrupt(self):
        """Test run_interactive_chat with KeyboardInterrupt."""
        mock_agent = Mock()

        with patch("spade_llm.agent.chat_agent.safe_input") as mock_input:
            with patch("builtins.print") as mock_print:
                # Raise KeyboardInterrupt
                mock_input.side_effect = KeyboardInterrupt()

                await run_interactive_chat(mock_agent)

                # Should print interrupt message
                print_calls = [call[0][0] for call in mock_print.call_args_list]
                assert any("Chat interrupted by user" in call for call in print_calls)

    @pytest.mark.asyncio
    async def test_run_interactive_chat_exception_handling(self):
        """Test run_interactive_chat exception handling."""
        mock_agent = Mock()
        mock_agent.send_message = Mock(side_effect=Exception("Test error"))

        with patch("spade_llm.agent.chat_agent.safe_input") as mock_input:
            with patch("builtins.print") as mock_print:
                # First call raises exception, second returns exit
                mock_input.side_effect = ["Hello", "exit"]

                await run_interactive_chat(mock_agent)

                # Should print error message and continue
                print_calls = [call[0][0] for call in mock_print.call_args_list]
                assert any("Error in chat loop" in call for call in print_calls)


class TestChatAgentEdgeCases:
    """Test edge cases for ChatAgent."""

    def test_very_long_target_jid(self):
        """Test with very long target JID."""
        long_jid = "a" * 1000 + "@localhost"

        agent = ChatAgent(jid="chat@localhost", password="password", target_agent_jid=long_jid)

        assert agent.target_agent_jid == long_jid

    def test_all_callbacks_none(self):
        """Test with all callbacks set to None."""
        agent = ChatAgent(
            jid="chat@localhost",
            password="password",
            target_agent_jid="target@localhost",
            display_callback=None,
            on_message_sent=None,
            on_message_received=None,
        )

        assert agent.display_callback is None
        assert agent.on_message_sent is None
        assert agent.on_message_received is None

    @pytest.mark.asyncio
    async def test_concurrent_message_sending(self):
        """Test sending multiple messages concurrently."""
        agent = ChatAgent(jid="chat@localhost", password="password", target_agent_jid="target@localhost")

        agent.send = AsyncMock()

        # Send multiple messages concurrently
        tasks = [agent.send_message_async(f"Message {i}") for i in range(5)]

        await asyncio.gather(*tasks)

        # Should have sent all messages
        assert agent.send.call_count == 5


class TestChatAgentStop:
    @pytest.mark.asyncio
    async def test_kill_wakes_up_the_send_behaviour(self):
        agent = make_agent()
        behaviour = agent.SendBehaviour()
        behaviour.set_agent(agent)
        behaviour.send = AsyncMock()

        task = asyncio.create_task(behaviour.run())
        await asyncio.sleep(0)
        behaviour.kill()
        await asyncio.wait_for(task, 1)

        assert behaviour.is_killed()
        behaviour.send.assert_not_called()

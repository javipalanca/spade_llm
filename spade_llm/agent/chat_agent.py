"""Chat Agent implementation for SPADE_LLM."""

import asyncio
import logging
import math
import sys
import uuid
from typing import Any, Callable, Dict, Optional

from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message

from ..multiagent.handoff import HANDOFF_FROM, get_handoff_metadata
from ..tracing import inject_trace_context

logger = logging.getLogger("spade_llm.agent.chat")


def _new_thread() -> str:
    return f"chat-{uuid.uuid4().hex[:12]}"


class ChatAgent(Agent):
    """
    A SPADE agent that acts as an interface between human users and other agents.

    This agent provides a standardized way to:

    - Send the user's messages to a target agent, all in the same conversation
      (the ``thread`` of the session), so the target agent remembers what was said
    - Receive the answers and display them, also while they are streamed
      (``message_type="llm_stream"``)
    - Answer the questions of interrupts and tool approvals: when the target agent
      asks something, the next message of the user is the answer
    - Follow handoffs: when the target agent transfers the conversation to another
      agent, the answer comes from that agent, which is the target from then on

    Example:
        ```python
        chat = ChatAgent("user@localhost", "pwd", target_agent_jid="assistant@localhost")
        await chat.start()
        answer = await chat.ask("What is the capital of France?")
        ```
    """

    class SendBehaviour(CyclicBehaviour):
        """Sends the messages queued by :meth:`ChatAgent.send_message`."""

        async def run(self):
            text = await self.agent._outbox.get()
            if text is None:  # woken up by kill()
                return
            await self.agent._deliver(text, self)

        def kill(self, exit_code: Any = None) -> None:
            super().kill(exit_code)
            # Wake up the wait for the next message, so the agent stops at once
            if self.agent is not None:
                self.agent._outbox.put_nowait(None)

    class ReceiveBehaviour(CyclicBehaviour):
        """Receives the answers, stream messages and questions of the target agent."""

        async def run(self):
            msg = await self.receive(timeout=math.inf)
            if msg:
                self.agent._handle_incoming(msg)

    def __init__(
        self,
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
        **kwargs: Any,
    ):
        """
        Initialize the chat agent.

        Args:
            jid: The Jabber ID of this agent
            password: The password for this agent
            target_agent_jid: The JID of the agent to communicate with
            display_callback: Optional callback for customizing how responses are displayed
                            (receives message_body, sender_jid)
            on_message_sent: Optional callback called after sending a message
                           (receives message_body, recipient_jid)
            on_message_received: Optional callback called after receiving a message
                               (receives message_body, sender_jid)
            on_stream_chunk: Optional callback called with each piece of a streamed answer
                (receives text, sender_jid). By default, the pieces are printed as they
                arrive when there is no ``display_callback``.
            verbose: Whether to log detailed information
            thread: The conversation of the session. By default, a new one: the target
                agent keeps the history of the whole session. See :meth:`new_conversation`.
            verify_security: Whether to verify security certificates
            **kwargs: Other arguments of ``spade.agent.Agent`` (e.g. ``port``).
        """
        super().__init__(jid, password, verify_security=verify_security, **kwargs)

        self.target_agent_jid = target_agent_jid
        self.display_callback = display_callback
        self.on_message_sent = on_message_sent
        self.on_message_received = on_message_received
        self.on_stream_chunk = on_stream_chunk
        self.verbose = verbose
        self.thread = thread or _new_thread()

        #: The last answer (or question) received
        self.last_response: Optional[Message] = None
        #: Question of the target agent waiting for an answer: (sender, interrupt id)
        self.pending_question: Optional[tuple] = None

        self._outbox: "asyncio.Queue[str]" = asyncio.Queue()
        self._response_event = asyncio.Event()
        self._response_event.set()  # Not waiting for anything yet
        self._streams: Dict[str, str] = {}  # text received per stream id

    async def setup(self):
        """Set up the chat agent with send and receive behaviours."""
        logger.info(f"ChatAgent {self.jid} starting, will communicate with {self.target_agent_jid}")
        self.add_behaviour(self.SendBehaviour())
        self.add_behaviour(self.ReceiveBehaviour())

    def new_conversation(self, thread: Optional[str] = None) -> str:
        """Start a new conversation with the target agent (it forgets the previous one)."""
        self.thread = thread or _new_thread()
        self.pending_question = None
        return self.thread

    # Sending

    def _build_message(self, text: str) -> Message:
        """The message for a text of the user: the answer to a pending question, or a new message."""
        if self.pending_question:
            to, thread = self.pending_question
            self.pending_question = None
        else:
            to, thread = self.target_agent_jid, self.thread
        msg = Message(to=str(to), body=text, thread=thread)
        msg.set_metadata("performative", "request")
        msg.set_metadata("message_type", "llm")  # Mark as LLM-targeted message
        inject_trace_context(msg)
        return msg

    async def _deliver(self, text: str, sender: Any) -> None:
        msg = self._build_message(text)
        if self.verbose:
            logger.info(f"ChatAgent sending: '{text}' to {msg.to}")
        await sender.send(msg)
        if self.on_message_sent:
            self.on_message_sent(text, str(msg.to))

    def send_message(self, message: str):
        """
        Queue a message to be sent to the target agent.

        Args:
            message: The message to send
        """
        self._response_event.clear()
        self._outbox.put_nowait(message)

    async def send_message_async(self, message: str):
        """
        Send a message to the target agent asynchronously.

        Args:
            message: The message to send
        """
        self._response_event.clear()
        await self._deliver(message, self)

    async def ask(self, message: str, timeout: Optional[float] = 120.0) -> Optional[str]:
        """
        Send a message and wait for the answer.

        If the target agent asks a question instead (an interrupt or a tool approval), the
        question is returned: the next message (e.g. another ``ask``) is the answer to it.

        Args:
            message: The message to send
            timeout: Maximum time to wait in seconds (``None`` waits forever)

        Returns:
            The text of the answer, or None if it did not arrive in time.
        """
        await self.send_message_async(message)
        if not await self.wait_for_response(timeout):
            return None
        return self.last_response.body if self.last_response else None

    async def wait_for_response(self, timeout: Optional[float] = 120.0) -> bool:
        """
        Wait for a response to be received.

        Args:
            timeout: Maximum time to wait in seconds (``None`` waits forever)

        Returns:
            True if response was received, False if timeout
        """
        try:
            await asyncio.wait_for(self._response_event.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def is_waiting_response(self) -> bool:
        """
        Check if the agent is waiting for a response.

        Returns:
            True if waiting, False otherwise
        """
        return not self._response_event.is_set()

    # Receiving

    def _handle_incoming(self, msg: Message) -> None:
        message_type = msg.get_metadata("message_type")
        if message_type == "llm_stream":
            self._handle_stream_chunk(msg)
            return

        sender = str(msg.sender)
        if get_handoff_metadata(msg, HANDOFF_FROM) and msg.thread == self.thread:
            # The conversation was transferred: its new agent answers from now on
            new_target = sender.split("/", 1)[0]
            if new_target != str(self.target_agent_jid).split("/", 1)[0]:
                logger.info(f"Conversation {self.thread} transferred to {new_target}")
                self.target_agent_jid = new_target
        if message_type == "interrupt":
            # A question of the target agent: the next message of the user answers it
            self.pending_question = (sender, msg.thread)
        streamed = self._streams.pop(msg.get_metadata("stream_id") or "", None)
        self._display(msg, message_type, streamed)

        self.last_response = msg
        self._response_event.set()
        if self.on_message_received:
            self.on_message_received(msg.body, sender)

    def _handle_stream_chunk(self, msg: Message) -> None:
        """A piece of an answer that is being streamed."""
        sender = str(msg.sender)
        stream_id = msg.get_metadata("stream_id") or ""
        text = msg.body or ""
        printed = not self.display_callback and not self.on_stream_chunk
        if stream_id not in self._streams and printed:
            print(f"\nResponse from {msg.sender}: ", end="", flush=True)
        self._streams[stream_id] = self._streams.get(stream_id, "") + text
        if self.on_stream_chunk:
            self.on_stream_chunk(text, sender)
        elif printed:
            print(text, end="", flush=True)

    def _display(self, msg: Message, message_type: Optional[str], streamed: Optional[str]) -> None:
        """Show an answer (or a question): with ``display_callback``, or printed."""
        if self.display_callback:
            self.display_callback(msg.body, str(msg.sender))
        elif streamed is not None and not self.on_stream_chunk:
            # The answer was printed while it was streamed
            if streamed.strip() == (msg.body or "").strip():
                print()
            else:
                print(f"\nResponse from {msg.sender}: '{msg.body}'")
        elif message_type == "interrupt":
            print(f"\nQuestion from {msg.sender}: {msg.body}")
        else:
            print(f"\nResponse from {msg.sender}: '{msg.body}'")

    async def run_interactive(
        self,
        input_prompt: str = "> ",
        exit_command: str = "exit",
        response_timeout: float = 120.0,
    ):
        """
        Run an interactive chat session with this agent.

        Args:
            input_prompt: The prompt to display for user input
            exit_command: The command to exit the chat
            response_timeout: Maximum time to wait for responses in seconds
        """
        await run_interactive_chat(
            self,
            input_prompt=input_prompt,
            exit_command=exit_command,
            response_timeout=response_timeout,
        )


# Utility function for safe async input
async def safe_input(prompt: str = "") -> str:
    """
    Execute input() in a separate thread safely.

    Args:
        prompt: The prompt to display

    Returns:
        The user's input
    """
    sys.stdout.flush()  # Clear output buffer
    return await asyncio.to_thread(input, prompt)


async def run_interactive_chat(
    chat_agent: ChatAgent,
    input_prompt: str = "> ",
    exit_command: str = "exit",
    response_timeout: float = 120.0,
):
    """
    Run an interactive chat session with the chat agent using synchronized communication.

    Args:
        chat_agent: The ChatAgent instance to use
        input_prompt: The prompt to display for user input
        exit_command: The command to exit the chat
        response_timeout: Maximum time to wait for responses in seconds
    """
    print(f"\nChat session started. Type '{exit_command}' to quit.\n")

    while True:
        try:
            # Get user input safely
            user_input = await safe_input(input_prompt)

            if user_input.lower() == exit_command:
                break

            if user_input.strip():  # Only send non-empty messages
                # Send message
                chat_agent.send_message(user_input)

                # Wait for response with timeout
                response_received = await chat_agent.wait_for_response(response_timeout)

                if not response_received:
                    print("\nTimeout waiting for response")

        except KeyboardInterrupt:
            print("\nChat interrupted by user")
            break
        except Exception as e:
            print(f"Error in chat loop: {e}")
            continue

    print("\nChat session ended.")

"""
03 · Structured output: answers that follow a Pydantic model.

With ``output_schema`` the answer is the JSON of the model, ready to be parsed
by the agent that receives it.

Run it::

    python examples/03_structured_output.py
"""

from typing import List, Literal

import spade
from example_utils import choose_llm, make_provider, quiet
from pydantic import BaseModel

from spade_llm import ChatAgent, LLMAgent


class Ticket(BaseModel):
    summary: str
    category: Literal["billing", "technical", "other"]
    priority: Literal["low", "medium", "high"]
    tags: List[str]


async def main():
    provider = make_provider(
        [
            Ticket(
                summary="The app crashes when exporting a report to PDF",
                category="technical",
                priority="high",
                tags=["crash", "export", "pdf"],
            )
        ]
    )
    classifier = LLMAgent(
        "classifier@localhost",
        "secret",
        provider=provider,
        output_schema=Ticket,
        system_prompt="Classify the support requests.",
    )
    user = ChatAgent("user@localhost", "secret", target_agent_jid="classifier@localhost", display_callback=quiet)
    await classifier.start()
    await user.start()

    request = "Every time I export the monthly report to PDF the whole app closes. I need it today!"
    print(f"request > {request}")
    answer = await user.ask(request)
    ticket = Ticket.model_validate_json(answer)
    print(f"ticket  > {ticket!r}")
    print(f"The ticket goes to the {ticket.category} team with {ticket.priority} priority.")

    await user.stop()
    await classifier.stop()


if __name__ == "__main__":
    choose_llm()
    spade.run(main(), embedded_xmpp_server=True)

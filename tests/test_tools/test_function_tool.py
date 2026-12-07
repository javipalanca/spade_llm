"""Tests for the @tool decorator (FunctionTool)."""

import asyncio
from typing import Annotated, List, Literal, Optional

import pytest
from pydantic import BaseModel, Field

from spade_llm import LLMTool, ToolContext, tool
from spade_llm.interrupts import Interrupt
from spade_llm.tools.docstrings import parse_docstring
from spade_llm.tools.function_tool import FunctionTool


class Address(BaseModel):
    street: str
    zip_code: int


@tool
async def get_weather(
    city: str,
    unit: Literal["celsius", "fahrenheit"] = "celsius",
    days: Annotated[int, Field(ge=1, le=7, description="Number of days")] = 1,
) -> dict:
    """Get the weather of a city.

    Args:
        city: Name of the
            city to look up.
        unit (str): Temperature unit.
        days: Ignored, the Field description wins.

    Returns:
        The forecast.
    """
    return {"city": city, "unit": unit, "days": days}


class TestSchema:
    def test_is_an_llm_tool(self):
        assert isinstance(get_weather, FunctionTool)
        assert isinstance(get_weather, LLMTool)
        assert get_weather.name == "get_weather"

    def test_description_is_the_docstring_without_sections(self):
        assert get_weather.description == "Get the weather of a city."

    def test_parameters_from_type_hints_and_docstring(self):
        params = get_weather.parameters
        assert params["type"] == "object"
        assert params["required"] == ["city"]
        props = params["properties"]
        assert props["city"] == {"type": "string", "description": "Name of the city to look up."}
        assert props["unit"]["enum"] == ["celsius", "fahrenheit"]
        assert props["unit"]["default"] == "celsius"
        assert props["unit"]["description"] == "Temperature unit."
        assert props["days"]["description"] == "Number of days"
        assert props["days"]["minimum"] == 1 and props["days"]["maximum"] == 7

    def test_no_titles_in_schema(self):
        assert "title" not in str(get_weather.parameters)

    def test_openai_format(self):
        openai_tool = get_weather.to_openai_tool()
        assert openai_tool["type"] == "function"
        assert openai_tool["function"]["name"] == "get_weather"
        assert openai_tool["function"]["parameters"] == get_weather.parameters

    def test_pydantic_model_and_list_parameters(self):
        @tool
        def register(address: Address, tags: List[str], note: Optional[str] = None) -> str:
            """Register an address."""
            return "ok"

        params = register.parameters
        assert params["required"] == ["address", "tags"]
        assert params["properties"]["address"] == {"$ref": "#/$defs/Address"}
        assert params["$defs"]["Address"]["required"] == ["street", "zip_code"]
        assert params["properties"]["tags"] == {"type": "array", "items": {"type": "string"}}

    def test_options(self):
        @tool(name="add-numbers", description="Adds", strict=True)
        def add(a: int, b: int) -> int:
            """Not used."""
            return a + b

        assert add.name == "add-numbers"
        assert add.description == "Adds"
        assert add.strict is True
        assert add.parameters["additionalProperties"] is False
        assert add.to_openai_tool()["function"]["strict"] is True

    def test_function_without_hints_or_docstring(self):
        @tool
        def echo(text):
            return text

        assert echo.description == "echo"
        assert echo.parameters["properties"] == {"text": {}}
        assert echo.parameters["required"] == ["text"]

    def test_context_parameter_is_hidden(self):
        @tool
        def whoami(ctx: ToolContext, greeting: str = "hi") -> str:
            """Say who is asking."""
            return f"{greeting} {ctx.conversation_id}"

        assert list(whoami.parameters["properties"]) == ["greeting"]
        assert whoami.context_param == "ctx"


class TestExecution:
    @pytest.mark.asyncio
    async def test_arguments_are_validated_and_converted(self):
        assert await get_weather.execute(city="Valencia", days="3") == {
            "city": "Valencia",
            "unit": "celsius",
            "days": 3,
        }

    @pytest.mark.asyncio
    async def test_invalid_arguments_give_a_clear_error(self):
        with pytest.raises(ValueError, match=r"days: Input should be less than or equal to 7"):
            await get_weather.execute(city="Valencia", days=10)
        with pytest.raises(ValueError, match=r"city: Field required"):
            await get_weather.execute()

    @pytest.mark.asyncio
    async def test_strict_rejects_unknown_arguments(self):
        @tool(strict=True)
        def add(a: int, b: int) -> int:
            return a + b

        with pytest.raises(ValueError, match="c: Extra inputs are not permitted"):
            await add.execute(a=1, b=2, c=3)

    @pytest.mark.asyncio
    async def test_non_strict_ignores_unknown_arguments(self):
        @tool
        def add(a: int, b: int) -> int:
            return a + b

        assert await add.execute(a=1, b=2, extra=True) == 3

    @pytest.mark.asyncio
    async def test_pydantic_arguments_are_instantiated(self):
        @tool
        def zip_of(address: Address) -> int:
            return address.zip_code

        assert await zip_of.execute(address={"street": "Main", "zip_code": "46022"}) == 46022

    @pytest.mark.asyncio
    async def test_sync_function_runs_in_a_thread(self):
        @tool
        def blocking() -> str:
            try:
                asyncio.get_running_loop()
                return "in loop"
            except RuntimeError:
                return "in thread"

        assert await blocking.execute() == "in thread"

    @pytest.mark.asyncio
    async def test_context_is_injected(self):
        @tool
        def whoami(ctx: ToolContext) -> str:
            return f"{ctx.conversation_id}/{ctx.tool_call_id}/{ctx.state.get('user')}"

        ctx = ToolContext(conversation_id="conv-1", tool_call_id="call-1", state={"user": "ana"})
        assert await whoami.execute(_tool_context=ctx) == "conv-1/call-1/ana"
        # Without a context (e.g. called outside an agent) an empty one is given
        assert await whoami.execute() == "//None"

    def test_direct_call_runs_the_function(self):
        @tool
        def add(a: int, b: int) -> int:
            return a + b

        assert add(2, 3) == 5


class TestInterrupt:
    def test_interrupt_raises_then_returns_the_answer(self):
        ctx = ToolContext(conversation_id="c")
        with pytest.raises(Interrupt) as info:
            ctx.interrupt("Approve?", to="boss@localhost", context="big amount")
        assert info.value.question == "Approve?"
        assert info.value.to == "boss@localhost"
        assert info.value.context == "big amount"

        ctx = ToolContext(conversation_id="c", resume_value="yes")
        assert ctx.interrupt("Approve?") == "yes"
        # The answer is used once
        with pytest.raises(Interrupt):
            ctx.interrupt("Approve again?")

    def test_requires_approval(self):
        @tool(requires_approval=True)
        def delete(path: str) -> str:
            return "deleted"

        @tool(requires_approval=lambda amount: amount > 100)
        def pay(amount: float) -> str:
            return "paid"

        @tool
        def read(path: str) -> str:
            return "content"

        assert delete.needs_approval({"path": "x"})
        assert pay.needs_approval({"amount": 500}) and not pay.needs_approval({"amount": 5})
        assert not read.needs_approval({"path": "x"})


class TestParseDocstring:
    def test_google_style(self):
        description, params = parse_docstring(
            """Summary line.

            More details.

            Args:
                a (int): First.
                b: Second,
                    on two lines.

            Returns:
                Something.

            Raises:
                ValueError: never.
            """
        )
        assert description == "Summary line.\n\nMore details."
        assert params == {"a": "First.", "b": "Second, on two lines."}

    def test_sphinx_style(self):
        description, params = parse_docstring(
            """Summary.

            :param a: First.
            :param int b: Second
                continued.
            :returns: Something.
            """
        )
        assert description == "Summary."
        assert params == {"a": "First.", "b": "Second continued."}

    def test_empty(self):
        assert parse_docstring(None) == ("", {})

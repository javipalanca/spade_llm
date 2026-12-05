"""Tools defined from Python functions: the ``@tool`` decorator."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import typing
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Dict, Optional, Tuple, Union, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic.fields import FieldInfo

from ..hooks import CallbackContext
from ..interrupts import Interrupt
from .llm_tool import LLMTool

logger = logging.getLogger("spade_llm.tools")


@dataclass
class ToolContext(CallbackContext):
    """
    Context given to a tool that declares a parameter of this type.

    Besides what :class:`~spade_llm.hooks.CallbackContext` offers (conversation id,
    message, agent, per-conversation ``state``) it can pause the conversation to
    ask someone a question with :meth:`interrupt`.

    Example:
        ```python
        @tool
        async def transfer(amount: float, ctx: ToolContext) -> str:
            \"\"\"Transfer money.\"\"\"
            if amount > 1000:
                answer = ctx.interrupt(f"Approve a transfer of {amount}?", to="boss@localhost")
                if not answer.lower().startswith("y"):
                    return "Transfer rejected"
            return "Done"
        ```
    """

    tool_call_id: str = ""
    tool_name: str = ""
    #: The answer to the interrupt of this tool call, when it is being resumed
    resume_value: Optional[str] = None

    def interrupt(self, question: str, to: Optional[str] = None, context: Optional[str] = None) -> str:
        """
        Ask a question and pause the conversation until it is answered.

        The first time, this raises :class:`~spade_llm.interrupts.Interrupt`: the
        agent sends the question and stops. When the answer arrives the tool is run
        again from the start, and this call returns the answer. The code before
        ``interrupt()`` therefore runs twice: keep it free of side effects.

        Args:
            question: The question.
            to: JID that must answer. By default the agent's ``interrupt_to``, or
                the sender of the message being answered.
            context: Extra information shown with the question.

        Returns:
            The answer.
        """
        if self.resume_value is not None:
            value, self.resume_value = self.resume_value, None
            return value
        raise Interrupt(question, to=to, context=context)


_SPECIAL_TYPES = (ToolContext, CallbackContext)


def _has_description(annotation: Any, default: Any) -> bool:
    """Whether the type (``Annotated[..., Field(description=...)]``) or the default (``Field``) describes the parameter."""
    if isinstance(default, FieldInfo) and default.description:
        return True
    if typing.get_origin(annotation) is Annotated:
        return any(isinstance(m, FieldInfo) and m.description for m in annotation.__metadata__)
    return False


def _is_context_param(annotation: Any) -> bool:
    return inspect.isclass(annotation) and issubclass(annotation, _SPECIAL_TYPES)


def _parse_docstring(doc: Optional[str]) -> Tuple[str, Dict[str, str]]:
    """
    Split a docstring into its description and the descriptions of its arguments.

    Understands Google style (``Args:`` sections) and Sphinx style (``:param x:``).
    """
    if not doc:
        return "", {}
    doc = inspect.cleandoc(doc)
    params: Dict[str, str] = {}

    for match in re.finditer(r"^:param\s+(?:[^:]*\s)?(\w+):\s*(.+(?:\n(?!:)[ \t]+.+)*)", doc, re.M):
        params[match.group(1)] = " ".join(match.group(2).split())

    description_lines = []
    section_re = re.compile(r"^(Args|Arguments|Parameters|Returns?|Raises|Yields?|Examples?|Notes?):\s*$")
    section = None  # current Google-style section
    in_field = False  # inside a Sphinx ":param:" field
    current = None
    args_indent = None
    for line in doc.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        header = section_re.match(stripped)
        if header and indent == 0:
            section, current, args_indent, in_field = header.group(1), None, None, False
            continue
        if stripped.startswith(":") and indent == 0:
            section, in_field = None, True
            continue
        if in_field and (indent > 0 or not stripped):
            continue
        in_field = False
        if section is not None and stripped and indent == 0:
            section = None  # back to free text
        if section in ("Args", "Arguments", "Parameters"):
            if not stripped:
                continue
            arg = re.match(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", stripped)
            if arg and (args_indent is None or indent == args_indent):
                args_indent, current = indent, arg.group(1)
                params[current] = arg.group(2).strip()
            elif current:
                params[current] = f"{params[current]} {stripped}".strip()
            continue
        if section is not None and indent > 0:
            continue  # body of Returns, Raises, Examples...
        section = None
        description_lines.append(line)

    description = "\n".join(description_lines).strip()
    return description, params


def _clean_schema(schema: Any) -> Any:
    """Remove the ``title`` entries Pydantic adds (noise for the LLM)."""
    if isinstance(schema, dict):
        cleaned = {}
        for key, value in schema.items():
            if key == "title" and isinstance(value, str):
                continue
            if key in ("properties", "$defs") and isinstance(value, dict):
                cleaned[key] = {name: _clean_schema(prop) for name, prop in value.items()}
            else:
                cleaned[key] = _clean_schema(value)
        return cleaned
    if isinstance(schema, list):
        return [_clean_schema(item) for item in schema]
    return schema


class FunctionTool(LLMTool):
    """
    A tool built from a Python function (sync or async).

    The JSON Schema of its parameters comes from the type hints (any type Pydantic
    understands: ``int``, ``Literal``, ``list[str]``, Pydantic models, ``Annotated``
    with ``Field``...), the defaults and the docstring. The arguments sent by the
    LLM are validated and converted before calling the function; invalid
    arguments give the LLM an error it can correct.

    A parameter typed :class:`ToolContext` receives the context of the call and is
    not shown to the LLM.

    Usually created with the :func:`tool` decorator.
    """

    accepts_tool_context = True

    def __init__(
        self,
        func: Callable[..., Any],
        name: Optional[str] = None,
        description: Optional[str] = None,
        strict: bool = False,
        requires_approval: Union[bool, Callable[..., bool]] = False,
    ):
        """
        Args:
            func: The function.
            name: Tool name (default: the function name).
            description: Tool description (default: the docstring without its argument sections).
            strict: Ask the provider for strict argument validation (OpenAI ``strict``) and
                reject arguments the function does not declare.
            requires_approval: If True (or a function of the arguments returning True),
                the agent asks for approval before running the tool (see ``interrupt_to``).
        """
        doc_description, param_docs = _parse_docstring(inspect.getdoc(func))
        self.requires_approval = requires_approval
        self.context_param: Optional[str] = None
        self._original = func
        self.args_model = self._build_model(func, name or func.__name__, param_docs, strict)

        schema = _clean_schema(self.args_model.model_json_schema())
        schema.setdefault("properties", {})
        schema.setdefault("required", [])
        if strict:
            schema["additionalProperties"] = False

        super().__init__(
            name=name or func.__name__,
            description=description or doc_description or func.__name__,
            parameters=schema,
            func=func,
            strict=strict,
        )
        self.__doc__ = func.__doc__
        self.__wrapped__ = func

    def _build_model(
        self, func: Callable[..., Any], name: str, param_docs: Dict[str, str], strict: bool
    ) -> type[BaseModel]:
        try:
            hints = typing.get_type_hints(func, include_extras=True)
        except Exception:  # unresolvable forward references: use the raw annotations
            hints = {}
        fields: Dict[str, Any] = {}
        for param in inspect.signature(func).parameters.values():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            annotation = hints.get(param.name, param.annotation)
            if annotation is inspect.Parameter.empty:
                annotation = Any
            if _is_context_param(annotation):
                self.context_param = param.name
                continue
            default = ... if param.default is inspect.Parameter.empty else param.default
            if param.name in param_docs and not _has_description(annotation, default):
                annotation = Annotated[annotation, Field(description=param_docs[param.name])]
            fields[param.name] = (annotation, default)

        config = ConfigDict(extra="forbid" if strict else "ignore", arbitrary_types_allowed=True)
        model_name = "".join(part.capitalize() for part in re.split(r"[^0-9a-zA-Z]+", name) if part) or "Tool"
        return create_model(f"{model_name}Args", __config__=config, **fields)

    def validate_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and convert the arguments sent by the LLM.

        Raises:
            ValueError: With a message for the LLM if they are invalid.
        """
        try:
            validated = self.args_model.model_validate(arguments or {})
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}" for err in e.errors()
            )
            raise ValueError(f"Invalid arguments for {self.name}: {problems}") from None
        return {field: getattr(validated, field) for field in type(validated).model_fields}

    async def execute(self, *, _tool_context: Optional[ToolContext] = None, **kwargs) -> Any:
        """Validate the arguments and call the function (sync functions run in a thread)."""
        arguments = self.validate_arguments(kwargs)
        if self.context_param:
            arguments[self.context_param] = _tool_context or ToolContext(conversation_id="", tool_name=self.name)
        if inspect.iscoroutinefunction(self.func):
            result = await self.func(**arguments)
        else:
            result = await asyncio.to_thread(self.func, **arguments)
            if inspect.isawaitable(result):
                result = await result
        return result

    def needs_approval(self, arguments: Dict[str, Any]) -> bool:
        """Whether a call with these arguments must be approved first."""
        if callable(self.requires_approval):
            try:
                return bool(self.requires_approval(**arguments))
            except TypeError:
                return bool(self.requires_approval(arguments))
        return bool(self.requires_approval)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the original function directly (handy in tests)."""
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:
        return f"FunctionTool(name={self.name!r})"


@overload
def tool(func: Callable[..., Any]) -> FunctionTool: ...


@overload
def tool(
    func: None = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    strict: bool = False,
    requires_approval: Union[bool, Callable[..., bool]] = False,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    func: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    strict: bool = False,
    requires_approval: Union[bool, Callable[..., bool]] = False,
):
    """
    Turn a function into a tool for an LLM agent.

    The schema of the parameters is taken from the type hints and the docstring
    (Google or Sphinx style), and the arguments are validated before each call.

    Example:
        ```python
        from typing import Literal
        from spade_llm import tool

        @tool
        async def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
            \"\"\"Get the current weather of a city.

            Args:
                city: Name of the city.
                unit: Temperature unit.
            \"\"\"
            ...

        @tool(requires_approval=True)
        def delete_file(path: str) -> str:
            \"\"\"Delete a file.\"\"\"
            ...

        agent = LLMAgent(..., tools=[get_weather, delete_file])
        ```

    Args:
        func: The function (when used as ``@tool`` without parentheses).
        name: Tool name (default: the function name).
        description: Description (default: the docstring).
        strict: Strict argument validation.
        requires_approval: Ask for approval before each call (bool or a function of
            the arguments).
    """

    def decorate(f: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(f, name=name, description=description, strict=strict, requires_approval=requires_approval)

    if func is not None:
        return decorate(func)
    return decorate

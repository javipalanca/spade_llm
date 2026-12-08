"""The description of a function and of its arguments, from its docstring (Google or Sphinx style)."""

import inspect
import re
from typing import Dict, List, Optional, Tuple

SECTION_RE = re.compile(r"^(Args|Arguments|Parameters|Returns?|Raises|Yields?|Examples?|Notes?):\s*$")
ARGUMENT_SECTIONS = ("Args", "Arguments", "Parameters")
GOOGLE_ARG_RE = re.compile(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
SPHINX_PARAM_RE = re.compile(r"^:param\s+(?:[^:]*\s)?(\w+):\s*(.+(?:\n(?!:)[ \t]+.+)*)", re.M)


def parse_docstring(doc: Optional[str]) -> Tuple[str, Dict[str, str]]:
    """
    Split a docstring into its description and the descriptions of its arguments.

    Understands Google style (``Args:`` sections) and Sphinx style (``:param x:``).

    Returns:
        The description (the free text) and the description of each argument.
    """
    if not doc:
        return "", {}
    doc = inspect.cleandoc(doc)
    params = parse_sphinx_params(doc)
    description, google_params = GoogleDocstring().parse(doc)
    params.update(google_params)
    return description, params


def parse_sphinx_params(doc: str) -> Dict[str, str]:
    """The descriptions of the ``:param x:`` fields of a docstring (Sphinx style)."""
    return {match.group(1): " ".join(match.group(2).split()) for match in SPHINX_PARAM_RE.finditer(doc)}


class GoogleDocstring:
    """
    Reads a docstring line by line: its free text and the arguments of its ``Args:``
    section (Google style). The other sections (``Returns:``, ``Raises:``...) and the
    Sphinx fields (``:param x:``, see :func:`parse_sphinx_params`) are skipped.
    """

    def __init__(self) -> None:
        self.description: List[str] = []
        self.params: Dict[str, str] = {}
        self.section: Optional[str] = None  # current section
        self.in_field = False  # inside a Sphinx field
        self.current: Optional[str] = None  # argument being described
        self.args_indent: Optional[int] = None  # indentation of the arguments

    def parse(self, doc: str) -> Tuple[str, Dict[str, str]]:
        for line in doc.splitlines():
            self.read_line(line)
        return "\n".join(self.description).strip(), self.params

    def read_line(self, line: str) -> None:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if indent == 0 and self._starts_block(stripped):
            return
        if self.in_field and (indent > 0 or not stripped):
            return
        self.in_field = False
        if self.section is not None and stripped and indent == 0:
            self.section = None  # back to free text
        if self.section in ARGUMENT_SECTIONS:
            self._read_argument(stripped, indent)
        elif self.section is None or indent == 0:
            # Free text (the body of Returns, Raises, Examples... is skipped)
            self.section = None
            self.description.append(line)

    def _starts_block(self, stripped: str) -> bool:
        """Whether the line starts a section (``Args:``...) or a Sphinx field (``:param x:``)."""
        header = SECTION_RE.match(stripped)
        if header:
            self.section, self.current, self.args_indent, self.in_field = header.group(1), None, None, False
            return True
        if stripped.startswith(":"):
            self.section, self.in_field = None, True
            return True
        return False

    def _read_argument(self, stripped: str, indent: int) -> None:
        """A line of the ``Args:`` section: a new argument, or more of the current one."""
        if not stripped:
            return
        argument = GOOGLE_ARG_RE.match(stripped)
        if argument and (self.args_indent is None or indent == self.args_indent):
            self.args_indent, self.current = indent, argument.group(1)
            self.params[self.current] = argument.group(2).strip()
        elif self.current:
            self.params[self.current] = f"{self.params[self.current]} {stripped}".strip()

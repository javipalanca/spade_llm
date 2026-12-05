"""Token and cost accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class Usage:
    """
    Tokens and cost of the LLM calls of a conversation (or of a whole agent).

    Attributes:
        llm_calls: Number of LLM calls.
        input_tokens: Prompt tokens.
        output_tokens: Completion tokens.
        total_tokens: Input plus output tokens.
        cost: Estimated cost in USD (from LiteLLM's price list; 0 when unknown).
    """

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0

    def add(self, usage: Optional[Dict[str, Any]], cost: Optional[float] = None) -> None:
        """Add one LLM call with its usage (``input_tokens``, ``output_tokens``, ``total_tokens``)."""
        self.llm_calls += 1
        usage = usage or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += int(usage.get("total_tokens") or (input_tokens + output_tokens))
        if cost:
            self.cost += float(cost)

    def __iadd__(self, other: "Usage") -> "Usage":
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.cost += other.cost
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Usage":
        return cls(**{k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__})

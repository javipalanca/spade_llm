"""Attributes of an object that are kept by another object it is made of."""

from typing import Any, Optional


class Delegated:
    """
    An attribute kept by a component of the object: ``obj.<name>`` reads and
    writes ``obj.<component>.<attribute>``.

    Example:
        ```python
        class Behaviour:
            provider = Delegated("model")  # behaviour.provider is behaviour.model.provider
        ```
    """

    def __init__(self, component: str, attribute: Optional[str] = None):
        self.component = component
        self.attribute = attribute

    def __set_name__(self, owner: type, name: str) -> None:
        self.attribute = self.attribute or name

    def __get__(self, obj: Any, owner: Optional[type] = None) -> Any:
        if obj is None:
            return self
        return getattr(getattr(obj, self.component), self.attribute)

    def __set__(self, obj: Any, value: Any) -> None:
        setattr(getattr(obj, self.component), self.attribute, value)

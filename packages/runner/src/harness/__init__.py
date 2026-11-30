from dataclasses import dataclass


def prepare(function):
    """Marks `(request: dict) -> dict`, run on each chat or completion request before the model."""
    function.harness_role = "prepare"
    return function


def context(function):
    """Marks `(messages: list[dict]) -> list[dict]`, run on the chat messages before every model
    call of the tool loop; the model sees what it returns."""
    function.harness_role = "context"
    return function


def tool(function):
    """Marks a typed function the model may call; its docstring describes it and every parameter."""
    function.harness_role = "tool"
    return function


def check(function):
    """Marks `(text: str) -> str | Retry | Block`, run on the final answer."""
    function.harness_role = "check"
    return function


@dataclass(frozen=True)
class Retry:
    """Rejects the answer; the model reads the error and answers again."""

    error: str


@dataclass(frozen=True)
class Block:
    """Refuses the answer; the client gets the reason instead."""

    reason: str

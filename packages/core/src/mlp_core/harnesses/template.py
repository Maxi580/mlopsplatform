from harness import Block, Retry, check, context, prepare, tool


@prepare
def prepare_request(request: dict) -> dict:
    """Runs before the model and returns the chat or completion request it should get."""
    return request


@context
def shape_context(messages: list[dict]) -> list[dict]:
    """Runs before every model call of the tool loop and returns the messages the model sees."""
    return messages


@tool
def example_tool(text: str) -> str:
    """Says what the tool does; the model reads this to decide when to call it.

    Args:
        text: Says what the model should pass here.
    """
    return text


@check
def check_answer(text: str) -> str | Retry | Block:
    """Runs on the final answer: return it, edited or not, or Retry("why") or Block("why")."""
    return text

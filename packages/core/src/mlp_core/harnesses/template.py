from harness import Block, Retry, check, prepare, tool


@prepare
def prepare_request(request: dict) -> dict:
    """Runs before the model and returns the chat or completion request it should get."""
    return request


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

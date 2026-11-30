from harness import context

# Tool results this new stay whole; older ones keep only their beginning.
KEEP_WHOLE = 3
KEEP_CHARACTERS = 500
SHORTENED = "\u2026(shortened)"


@context
def shorten_old_tool_results(messages: list[dict]) -> list[dict]:
    """Shortens every tool result but the newest few, so they don't fill the context."""
    results = [index for index, message in enumerate(messages) if message["role"] == "tool"]
    shortened = 0
    for index in results[: max(len(results) - KEEP_WHOLE, 0)]:
        content = messages[index].get("content") or ""
        if isinstance(content, str) and len(content) > KEEP_CHARACTERS:
            messages[index] = {**messages[index], "content": content[:KEEP_CHARACTERS] + SHORTENED}
            shortened += 1
    print(f"shortened {shortened} tool results")
    return messages

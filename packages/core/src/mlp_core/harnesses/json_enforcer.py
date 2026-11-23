import json

import jsonschema

from harness import Retry, check, prepare

# The JSON Schema every answer must match; edit it to fit your answers.
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


@prepare
def ask_for_json(request: dict) -> dict:
    """Asks vLLM for JSON matching SCHEMA, unless the model may call tools."""
    # Forced JSON would keep the model from calling tools; `check` still holds it to the schema.
    if request.get("tools") or "messages" not in request:
        return request
    schema = {"name": "answer", "schema": SCHEMA}
    return {**request, "response_format": {"type": "json_schema", "json_schema": schema}}


@check
def matches_schema(text: str) -> str | Retry:
    """Passes JSON matching SCHEMA; anything else goes back to the model with the error."""
    try:
        jsonschema.validate(json.loads(text), SCHEMA)
    except (ValueError, jsonschema.ValidationError) as error:
        return Retry(f"answer with JSON matching this schema: {json.dumps(SCHEMA)} ({error})")
    return text

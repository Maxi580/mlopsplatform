import base64
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Harness:
    """One Harness an Endpoint runs: its settings and its functions by role."""

    name: str
    check_mode: str
    max_retries: int
    window_size: int
    functions: list[dict]

    def functions_of(self, role: str) -> list[str]:
        return [function["name"] for function in self.functions if function["role"] == role]


@dataclass(frozen=True)
class EndpointHarnesses:
    """What the Endpoint Key check said the Endpoint runs around its model, and which version of
    its Documents it gives it."""

    endpoint: str
    system_prompt: str
    harnesses: list[Harness]
    limits: dict[str, int]
    # None serves without tool calling; and None for an Endpoint without Documents.
    tool_parser: str | None = None
    documents_version: str | None = None

    def checks(self, mode: str) -> list[Harness]:
        return [h for h in self.harnesses if h.check_mode == mode and h.functions_of("check")]


def endpoint_harnesses(header: str | None) -> EndpointHarnesses | None:
    """The header's Harnesses, system prompt and Documents; None for an Endpoint without any."""
    if not header:
        return None
    found = json.loads(base64.b64decode(header))
    harnesses = [Harness(**harness) for harness in found["harnesses"]]
    documents_version = found.get("documents_version")
    if not harnesses and not found["system_prompt"] and not documents_version:
        return None
    return EndpointHarnesses(
        found["endpoint"],
        found["system_prompt"],
        harnesses,
        found["limits"],
        found.get("tool_parser"),
        documents_version,
    )

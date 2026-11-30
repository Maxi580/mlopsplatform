import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass

import httpx2 as httpx

from mlp_core import api_paths, config
from mlp_proxy.documents import text_of

logger = logging.getLogger(__name__)
# The Decision Model's own timeout is DECISION_TIMEOUT; this one is for the API.
client = httpx.AsyncClient(timeout=30)
# When the candidates were read, and the Router they make.
cached: tuple[float, "Router"] | None = None


@dataclass(frozen=True)
class Candidate:
    """A running Endpoint the Router may send a request to, as the API names it."""

    name: str
    parameter_count: int | None
    tags: list[str]
    notes: list[dict]
    tools: bool
    max_model_len: int | None
    # As the Endpoint Key check names them for a request to this Endpoint.
    upstream: str
    experiment: str
    harnesses: str


@dataclass(frozen=True)
class Router:
    prompt: str
    # Its vLLM's `url` and served `model`; None while it doesn't run.
    decision_model: dict | None
    candidates: list[Candidate]


@dataclass(frozen=True)
class Decision:
    candidates: list[str]
    fitting: list[str]
    # The candidates to try in order: the fitting ones by size, then the rest by size.
    ranked: list[Candidate]
    reason: str


class NoCandidate(Exception):
    """No running Endpoint can answer the request; says why."""


async def routed_decision(request: dict, router: Router, decide) -> Decision:
    """The candidates to try for the chat, best first, and why; NoCandidate if none can answer."""
    # 1. Only those the client allows, that can call its tools and fit it.
    candidates = fitting_candidates(request, router.candidates)

    # 2. Which fit, as the Decision Model rates the request; a failed or slow one rates none.
    if len(candidates) == 1:
        fitting, reason = [candidates[0].name], "The only candidate."
    else:
        try:
            timeout = config.DECISION_TIMEOUT.total_seconds()
            fitting, reason = await asyncio.wait_for(decide(request, router, candidates), timeout)
        except Exception:
            logger.warning("The Decision Model did not answer", exc_info=True)
            fitting, reason = [], "The Decision Model did not answer, so the largest answers."

    # 3. The largest fitting one wins, ties in the model's order; none fitting, the largest.
    def by_size(found: Candidate) -> int:
        return -(found.parameter_count or 0)

    named = {found.name: found for found in candidates}
    chosen = [named[name] for name in dict.fromkeys(fitting) if name in named]
    rest = [found for found in candidates if found not in chosen]
    ranked = sorted(chosen, key=by_size) + sorted(rest, key=by_size)
    return Decision([found.name for found in candidates], fitting, ranked, reason)


def fitting_candidates(request: dict, candidates: list[Candidate]) -> list[Candidate]:
    """The candidates the request allows, can call its tools and fit it; else NoCandidate."""
    if not candidates:
        raise NoCandidate("No Endpoint runs")
    allowed = request.get("allowed_endpoints")
    if allowed is not None:
        candidates = [found for found in candidates if found.name in allowed]
        if not candidates:
            raise NoCandidate("No running Endpoint is in allowed_endpoints")
    if request.get("tools"):
        candidates = [found for found in candidates if found.tools]
        if not candidates:
            raise NoCandidate("No allowed running Endpoint can call tools")
    needed = request_tokens(request)
    candidates = [
        found
        for found in candidates
        if found.max_model_len is None or found.max_model_len >= needed
    ]
    if not candidates:
        raise NoCandidate(f"No allowed running Endpoint fits a request of about {needed} tokens")
    return candidates


def request_tokens(request: dict) -> int:
    """About the tokens of its messages and tools, and the answer it allows."""
    prompt = json.dumps([request.get("messages"), request.get("tools")])
    answer = request.get("max_completion_tokens") or request.get("max_tokens") or 0
    return len(prompt) // config.CHARACTERS_PER_TOKEN + answer


async def ask_decision_model(
    request: dict, router: Router, candidates: list[Candidate]
) -> tuple[list[str], str]:
    """The candidates the Decision Model finds fitting, best first, and its reason."""
    if router.decision_model is None:
        raise RuntimeError("No Decision Model runs")
    names = [found.name for found in candidates]
    schema = {
        "type": "object",
        "properties": {
            "fitting": {"type": "array", "items": {"enum": names}},
            "reason": {"type": "string"},
        },
        "required": ["fitting", "reason"],
    }
    asked = {
        "model": router.decision_model["model"],
        "messages": [
            {"role": "system", "content": router.prompt},
            {"role": "user", "content": decision_message(request, candidates)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "routing", "schema": schema},
        },
        "temperature": 0,
        "max_tokens": config.DECISION_MAX_TOKENS,
    }
    response = await client.post(f"{router.decision_model['url']}/v1/chat/completions", json=asked)
    response.raise_for_status()
    answer = json.loads(response.json()["choices"][0]["message"]["content"])
    return [name for name in answer["fitting"] if isinstance(name, str)], str(answer["reason"])


def decision_message(request: dict, candidates: list[Candidate]) -> str:
    """Each candidate with its size, tags and notes, then the conversation's most recent part."""
    lines = ["## Candidates"]
    for found in candidates:
        size = found.parameter_count
        described = f"{size / 1e9:.1f}B parameters" if size else "size unknown"
        tags = f"; tags: {', '.join(found.tags)}" if found.tags else ""
        lines.append(f"- {found.name} ({described}){tags}")
        lines += [f"  {note['label']}: {note['text']}" for note in found.notes]
    conversation = "\n".join(
        f"{message.get('role')}: {text_of(message.get('content'))}"
        for message in request.get("messages") or []
    )
    budget = config.DECISION_CONVERSATION_TOKENS * config.CHARACTERS_PER_TOKEN
    lines += ["", "## Conversation (its most recent part)", conversation[-budget:]]
    return "\n".join(lines)


async def current_router() -> Router:
    """The Router as the API names it, read again once the cached one is older than the cache."""
    global cached
    if (
        cached is None
        or time.monotonic() - cached[0] > config.ROUTER_CANDIDATES_CACHE.total_seconds()
    ):
        headers = {"authorization": f"Bearer {os.environ[config.INTERNAL_TOKEN_ENV]}"}
        response = await client.get(
            f"{os.environ['API_URL']}{api_paths.ROUTER_CANDIDATES}", headers=headers
        )
        response.raise_for_status()
        read = response.json()
        candidates = [Candidate(**found) for found in read["candidates"]]
        cached = (time.monotonic(), Router(read["prompt"], read["decision_model"], candidates))
    return cached[1]

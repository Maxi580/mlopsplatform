import asyncio
import logging
import os
import time
from collections.abc import Callable
from contextlib import AsyncExitStack
from datetime import UTC, datetime

import httpx2 as httpx
from mcp import Client
from pydantic_ai import RunUsage

from mlp_core import api_paths, config
from mlp_proxy.endpoint_harnesses import EndpointHarnesses

logger = logging.getLogger(__name__)
api = httpx.AsyncClient(timeout=30)


def runner():
    """Where the Runner serves Harnesses over MCP; tests swap in a server of their own."""
    return f"{os.environ['RUNNER_URL']}{config.RUNNER_MCP_PATH}"


class HarnessCalls:
    """One request's calls to the Runner over MCP, with their rows, warnings and worst status."""

    def __init__(
        self, endpoint: EndpointHarnesses, trace_id: str | None, send_warning: Callable[[str], None]
    ):
        self.endpoint, self.trace_id, self.send_warning = endpoint, trace_id, send_warning
        self.rows: list[dict] = []
        # What the request's model calls used, retries and Subagents included, against its limits.
        self.usage = RunUsage()
        self.status = config.HARNESS_STATUSES[0]
        # The Runner's tools by `<harness>.<function>`; empty while it is unreachable.
        self.tools: dict = {}
        self.client: Client | None = None
        self.exit_stack = AsyncExitStack()

    async def __aenter__(self) -> "HarnessCalls":
        # Documents alone need no Runner.
        if not self.endpoint.harnesses:
            return self
        try:
            async with asyncio.timeout(config.RUNNER_CONNECT_TIMEOUT.total_seconds()):
                self.client = await self.exit_stack.enter_async_context(Client(runner()))
                self.tools = {tool.name: tool for tool in (await self.client.list_tools()).tools}
        except Exception as error:
            logger.warning("The Runner is unreachable: %s", error)
            self.client = None
        return self

    async def __aexit__(self, *exception) -> None:
        await self.exit_stack.aclose()
        # Recorded once answered; a failure loses rows, never an answer.
        if self.rows:
            await post_harness_calls(self.rows)

    async def call(
        self, harness: str, function: str, role: str, arguments: dict, retries: int = 0
    ) -> dict:
        """The Runner's answer: the call's `result`, or its `error` however it failed."""
        started = time.monotonic()
        answer = {"error": "the Runner is unreachable"}
        if self.client is not None:
            try:
                found = await self.client.call_tool(f"{harness}.{function}", arguments)
                answer = found.structured_content or {"error": "the Runner answered nothing"}
            except Exception as error:
                answer = {"error": f"the Runner failed: {error}"}
        status = "error" if "error" in answer else "ok"
        if role == "check" and status == "ok":
            status = next((key for key in ("retry", "block") if key in answer["result"]), status)
        duration_ms = answer.get("duration_ms", round((time.monotonic() - started) * 1000))
        error, output = answer.get("error"), answer.get("output", "")
        self.record(harness, function, role, status, duration_ms, error, output, retries)
        return answer

    def record(
        self,
        harness: str,
        function: str,
        role: str,
        status: str,
        duration_ms: int,
        error: str | None = None,
        output: str = "",
        retries: int = 0,
    ) -> None:
        self.rows.append(
            {
                "time": datetime.now(UTC).isoformat(),
                "harness": harness,
                "endpoint": self.endpoint.endpoint,
                "trace_id": self.trace_id,
                "role": role,
                "function": function,
                "status": status,
                "retries": retries,
                "duration_ms": duration_ms,
                "error": error,
                "output": output,
            }
        )

    def skip(self, harness: str, what: str) -> None:
        """A failed `prepare` or `check`: its Harness is skipped, and the response says so."""
        self.warn(harness, what)
        self.worsen("failed")

    def warn(self, harness: str, what: str) -> None:
        self.send_warning(f"{harness}: {what}")

    def worsen(self, status: str) -> None:
        statuses = config.HARNESS_STATUSES
        self.status = max(self.status, status, key=statuses.index)


async def post_harness_calls(rows: list[dict]) -> None:
    """Sends the rows to the API, which keeps them for each Harness's overview."""
    headers = {"authorization": f"Bearer {os.environ[config.INTERNAL_TOKEN_ENV]}"}
    try:
        url = f"{os.environ['API_URL']}{api_paths.HARNESS_CALLS}"
        (await api.post(url, json=rows, headers=headers)).raise_for_status()
    except Exception:
        logger.exception("Recording %d harness calls failed", len(rows))

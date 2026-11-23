import asyncio
import contextlib
import json
import os
import sys
import tempfile
import time

from mlp_core import config
from mlp_core.settings import Settings


class HarnessCodeError(Exception):
    """The Harness's code doesn't load: it doesn't import, or a decorated function is invalid."""


class HarnessProcesses:
    """A Harness's processes, each with its code loaded, answering one call at a time."""

    def __init__(self, code: str, secrets: dict[str, str], version: str, settings: Settings):
        self.code, self.secrets, self.version, self.settings = code, secrets, version, settings
        self.functions: list[dict] = []
        self.idle: asyncio.Queue[HarnessProcess] = asyncio.Queue()
        # Processes starting in place of failed ones, held so none is garbage-collected.
        self.replacing: set[asyncio.Task] = set()
        self.directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    async def start(self) -> list[dict]:
        """Its functions once every process loaded the code; else HarnessCodeError."""
        first = HarnessProcess(self)
        self.functions = await first.start()
        others = [
            HarnessProcess(self) for _ in range(self.settings.runner_processes_per_harness - 1)
        ]
        await asyncio.gather(*(process.start() for process in others))
        for process in [first, *others]:
            self.idle.put_nowait(process)
        return self.functions

    async def call(self, function: str, arguments: dict) -> dict:
        """The call's `result` or `error`, its `output` and `duration_ms`; waiting counts too."""
        role = next((found["role"] for found in self.functions if found["name"] == function), None)
        if role is None:
            return {"error": f"No function {function}", "output": "", "duration_ms": 0}
        timeout = (
            self.settings.harness_tool_timeout_seconds
            if role == "tool"
            else self.settings.harness_prepare_check_timeout_seconds
        )
        started = time.monotonic()
        try:
            async with asyncio.timeout(timeout):
                process = await self.idle.get()
                try:
                    answer = await process.ask({"function": function, "arguments": arguments})
                    self.idle.put_nowait(process)
                except BaseException:
                    # Timed out or crashed: a fresh process takes its place.
                    process.kill()
                    task = asyncio.get_running_loop().create_task(self.replace())
                    self.replacing.add(task)
                    task.add_done_callback(self.replacing.discard)
                    raise
        except TimeoutError:
            answer = {"error": f"timed out after {timeout:g} s", "output": ""}
        except (ConnectionError, ValueError) as error:
            answer = {"error": f"its process stopped: {error}", "output": ""}
        output = answer.get("output", "")[: config.HARNESS_OUTPUT_LIMIT]
        duration_ms = round((time.monotonic() - started) * 1000)
        return {**answer, "output": output, "duration_ms": duration_ms}

    async def replace(self) -> None:
        process = HarnessProcess(self)
        with contextlib.suppress(Exception):
            await process.start()
            self.idle.put_nowait(process)

    def stop(self) -> None:
        while not self.idle.empty():
            self.idle.get_nowait().kill()
        self.directory.cleanup()


class HarnessProcess:
    """One Python process with the Harness's code loaded, limited in memory, with its secrets."""

    def __init__(self, harness: HarnessProcesses):
        self.harness = harness
        self.process: asyncio.subprocess.Process | None = None

    async def start(self) -> list[dict]:
        """Its functions; HarnessCodeError with the Python error if the code doesn't load."""
        harness = self.harness
        # A fresh environment with only the platform's URLs and the secrets.
        urls = {
            name: os.environ[name] for name in config.RUNNER_PLATFORM_URLS if name in os.environ
        }
        self.process = await asyncio.create_subprocess_exec(
            *process_command(harness.settings),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=harness.directory.name,
            env={"PATH": os.defpath, **urls, **harness.secrets},
            limit=2**24,
        )
        try:
            loaded = await self.ask({"code": harness.code})
        except (ConnectionError, ValueError) as error:
            raise HarnessCodeError(
                f"The Harness's process stopped while loading: {error}"
            ) from None
        if "error" in loaded:
            self.kill()
            raise HarnessCodeError(loaded["error"])
        return loaded["functions"]

    async def ask(self, message: dict) -> dict:
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        await self.process.stdin.drain()
        line = await self.process.stdout.readline()
        if not line:
            raise ConnectionError(f"exit code {await self.process.wait()}")
        return json.loads(line)

    def kill(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            self.process.kill()


def process_command(settings: Settings) -> list[str]:
    """A fresh isolated Python running the Harness process, its memory capped as the Sandbox's."""
    limits = [f"--as={settings.harness_memory_mb * 2**20}"]
    python = [sys.executable, "-I", "-u", "-m", "mlp_runner.harness_process"]
    return ["prlimit", *limits, "--", *python]

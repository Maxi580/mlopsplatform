from collections.abc import Callable
from dataclasses import dataclass

from mlp_proxy.endpoint_harnesses import Harness
from mlp_proxy.harness_calls import HarnessCalls


class Blocked(Exception):
    """A `check` refused the answer."""

    def __init__(self, harness: str, reason: str):
        super().__init__(reason)
        self.harness, self.reason = harness, reason


@dataclass(frozen=True)
class Rejected:
    """A `whole` check's Retry: the model answers again, told why."""

    harness: Harness
    error: str


async def checked_whole(
    harnesses: list[Harness], text: str, calls: HarnessCalls, retries: dict[str, int]
) -> str | Rejected:
    """The answer as every `whole` check passed it, or the first Retry; Blocked if refused."""
    for harness in harnesses:
        for function in harness.functions_of("check"):
            answer = await calls.call(
                harness.name, function, "check", {"text": text}, retries.get(harness.name, 0)
            )
            if "error" in answer:
                # The rest of this Harness is skipped too.
                calls.skip(harness.name, f"{function} failed: {answer['error']}")
                break
            verdict = answer["result"]
            if "block" in verdict:
                raise Blocked(harness.name, verdict["block"])
            if "retry" in verdict:
                return Rejected(harness, verdict["retry"])
            text = verdict["text"]
    return text


class StreamChecks:
    """Cuts the answer into windows at whitespace and passes each through every `stream` check
    before it goes out."""

    def __init__(self, harnesses: list[Harness], calls: HarnessCalls, send: Callable[[str], None]):
        self.harnesses, self.calls, self.send = harnesses, calls, send
        self.size = max((harness.window_size for harness in harnesses), default=0)
        self.held = ""
        # What went out, as the checks edited it.
        self.text = ""

    async def add(self, text: str) -> None:
        if not self.harnesses:
            await self.pass_window(text)
            return
        self.held += text
        while self.held and len(self.held) >= self.size:
            # After the window's last whitespace; a window without any is cut at its size.
            cut = max(self.held.rfind(space, 0, self.size) for space in " \n\t") + 1 or self.size
            window, self.held = self.held[:cut], self.held[cut:]
            await self.pass_window(window)

    async def finish(self) -> None:
        if self.held:
            await self.pass_window(self.held)
            self.held = ""

    async def pass_window(self, window: str) -> None:
        for harness in self.harnesses:
            for function in harness.functions_of("check"):
                answer = await self.calls.call(harness.name, function, "check", {"text": window})
                verdict = answer.get("result") or {}
                if "block" in verdict:
                    raise Blocked(harness.name, verdict["block"])
                if "text" in verdict:
                    window = verdict["text"]
                else:
                    what = answer.get("error") or "a stream check can't retry"
                    self.calls.skip(harness.name, f"{function} failed: {what}")
                    break
        self.text += window
        self.send(window)

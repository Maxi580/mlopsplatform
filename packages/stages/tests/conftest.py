import json

import httpx2 as httpx
import pytest

from mlp_stages import sandbox


class FakeSandbox:
    """Answers each snippet with the status set for its code, else `error`; runs nothing."""

    def __init__(self):
        self.batches = []
        self.statuses = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        snippets = json.loads(request.content)
        self.batches.append([snippet["code"] for snippet in snippets])
        results = [
            {"status": self.statuses.get(snippet["code"], "error"), "stdout": "4\n", "stderr": ""}
            for snippet in snippets
        ]
        return httpx.Response(200, json=results)


@pytest.fixture
def fake_sandbox(monkeypatch):
    fake = FakeSandbox()
    monkeypatch.setenv("SANDBOX_URL", "http://sandbox.test:8090")
    monkeypatch.setattr(
        sandbox, "sandbox_client", lambda: httpx.Client(transport=httpx.MockTransport(fake.handle))
    )
    return fake

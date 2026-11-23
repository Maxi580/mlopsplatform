import httpx2
import pytest

from mlp_proxy import server


@pytest.fixture
def vllm(monkeypatch):
    """The upstream vLLM: answers from `answers` by path, and records each request it got."""
    calls, answers = [], {}

    def answer(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        status, body, content_type = answers[request.url.path]
        headers = {"content-type": content_type}
        return httpx2.Response(status, stream=httpx2.ByteStream(body), headers=headers)

    transport = httpx2.MockTransport(answer)
    monkeypatch.setattr(server, "client", httpx2.AsyncClient(transport=transport))
    return calls, answers

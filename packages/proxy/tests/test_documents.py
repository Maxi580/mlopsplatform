import json

import httpx2
import pytest

from mlp_core import config
from mlp_proxy import documents, harnessed_answer

from .test_harnesses import SUBAGENT, chat, finished, harness, routed
from .test_proxy import CHAT

HANDBOOK = "--- page 1 ---\nWelcome\n--- page 2 ---\nThe code word is PELICAN.\nBye"


class FakeApi:
    """The API's Document texts, and vLLM's `/v1/models` that says the Endpoint's context."""

    def __init__(self):
        self.version = "v1"
        self.documents = [{"name": "handbook.pdf", "pages": 2, "size": 900, "text": HANDBOOK}]
        self.max_model_len = 4096
        self.reads = []

    def answer(self, request: httpx2.Request) -> httpx2.Response:
        self.reads.append(request.url.path)
        if request.url.path == "/v1/models":
            data = [{"id": "chat", "max_model_len": self.max_model_len}]
            return httpx2.Response(200, json={"object": "list", "data": data})
        assert request.headers["authorization"] == "Bearer test-internal-token"
        return httpx2.Response(200, json={"version": self.version, "documents": self.documents})


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi()
    monkeypatch.setenv("API_URL", "http://api.mlp.test:8000")
    monkeypatch.setenv(config.INTERNAL_TOKEN_ENV, "test-internal-token")
    transport = httpx2.MockTransport(fake.answer)
    monkeypatch.setattr(documents, "client", httpx2.AsyncClient(transport=transport))
    monkeypatch.setattr(documents, "cached", {})
    monkeypatch.setattr(documents, "max_model_lens", {})
    return fake


def system_prompt(request: dict) -> str:
    return request["messages"][0]["content"]


def tool_result(request: dict) -> str:
    return request["messages"][-1]["content"]


def test_documents_that_fit_go_at_the_end_of_the_system_prompt(proxy, api, model):
    model.replies = [{"content": "PELICAN"}]

    response = chat(proxy, routed(system_prompt="Be brief.", documents_version="v1"))

    assert response.json()["choices"][0]["message"]["content"] == "PELICAN"
    assert system_prompt(model.requests[0]) == (
        f'Be brief.\n\n<documents>\n<document name="handbook.pdf">\n{HANDBOOK}\n</document>\n'
        "</documents>"
    )
    assert model.requests[0]["messages"][1:] == CHAT["messages"]
    assert "tools" not in model.requests[0]


def test_documents_over_the_budget_are_listed_and_read_with_file_tools(proxy, api, model, spans):
    api.max_model_len = 20
    model.replies = [
        {"tool_calls": [("grep_documents", {"pattern": "code WORD", "context_lines": 1})]},
        {"tool_calls": [("read_document", {"document": "handbook.pdf", "offset": 4, "limit": 2})]},
        {"tool_calls": [("list_documents", {"pattern": "*.pdf"})]},
        {"content": "PELICAN"},
    ]

    response = chat(proxy, routed(documents_version="v1"))

    assert response.json()["choices"][0]["message"]["content"] == "PELICAN"
    first = model.requests[0]
    assert system_prompt(first) == (
        "<documents>\nThese documents are too long to show here. Use list_documents, "
        "grep_documents and read_document.\n- handbook.pdf: 2 pages, 900 B\n</documents>"
    )
    offered = {tool["function"]["name"] for tool in first["tools"]}
    assert offered == {"list_documents", "grep_documents", "read_document"}
    assert tool_result(model.requests[1]) == (
        "handbook.pdf, line 4, page 2:\n3\t--- page 2 ---\n4\tThe code word is PELICAN.\n5\tBye"
    )
    assert tool_result(model.requests[2]) == "4\tThe code word is PELICAN.\n5\tBye"
    assert tool_result(model.requests[3]) == (
        f"handbook.pdf: 2 pages, 900 B, {len(HANDBOOK)} characters"
    )
    # The trace holds the steps, the final answer alone wouldn't show how it was found.
    attributes = finished(spans)
    steps = json.loads(attributes["mlp.steps"])
    assert [step["name"] for step in steps if step["type"] == "tool_call"] == [
        "grep_documents",
        "read_document",
        "list_documents",
    ]


def test_the_file_tools_cap_what_they_return(proxy, api, model, monkeypatch):
    api.max_model_len = 20
    lines = "\n".join(f"line {number}" for number in range(1, 61))
    api.documents = [{"name": "long.md", "pages": None, "size": len(lines), "text": lines}]
    monkeypatch.setattr(config, "DOCUMENT_READ_MAX_LINES", 20)
    monkeypatch.setattr(config, "DOCUMENT_READ_MAX_CHARACTERS", 100)
    model.replies = [
        {"tool_calls": [("grep_documents", {"pattern": "line"})]},
        {"tool_calls": [("read_document", {"document": "long.md"})]},
        {"tool_calls": [("read_document", {"document": "long.md", "offset": 50, "limit": 5})]},
        {"tool_calls": [("grep_documents", {"pattern": "("})]},
        {"tool_calls": [("read_document", {"document": "missing.md"})]},
        {"content": "Done."},
    ]

    chat(proxy, routed(documents_version="v1"))

    grepped = tool_result(model.requests[1])
    assert grepped.count("long.md, line") == 50
    assert grepped.endswith("…10 more; narrow the pattern")
    read = tool_result(model.requests[2]).splitlines()
    assert read[0] == "1\tline 1"
    assert sum(len(line) + 1 for line in read[:-1]) <= 100
    assert read[-1] == f"…call again with offset={len(read)}"
    assert tool_result(model.requests[3]) == "\n".join(
        [*(f"{n}\tline {n}" for n in range(50, 55)), "…call again with offset=55"]
    )
    assert tool_result(model.requests[4]).startswith("error: invalid pattern")
    assert tool_result(model.requests[5]).startswith("error: no Document missing.md")


def test_subagents_get_the_file_tools_too(proxy, api, model, runner):
    api.max_model_len = 20
    runner.add(
        "subagents.spawn_subagent",
        lambda task, role: {"result": {"system_prompt": "You research.", "task": task}},
        SUBAGENT,
    )
    model.replies = [
        {"tool_calls": [("spawn_subagent", {"task": "Find the code word.", "role": "researcher"})]},
        {"content": "PELICAN"},
        {"content": "PELICAN"},
    ]

    chat(proxy, routed(harness("subagents", {"spawn_subagent": "tool"}), documents_version="v1"))

    offered = {tool["function"]["name"] for tool in model.requests[1]["tools"]}
    assert {"grep_documents", "read_document", "list_documents"} <= offered


PASSAGES = [
    {"name": "faq.md", "pages": None, "size": 30, "text": "Shipping takes three days."},
    {"name": "handbook.pdf", "pages": 2, "size": 900, "text": HANDBOOK},
]


@pytest.fixture
def passages(api, monkeypatch):
    """Documents cut into a passage per line, so BM25 has several to rank."""
    api.max_model_len = 20
    api.documents = PASSAGES
    monkeypatch.setattr(config, "DOCUMENT_PASSAGE_CHARACTERS", 5)


def test_without_a_tool_parser_the_best_passages_go_into_the_system_prompt(proxy, passages, model):
    model.replies = [{"content": "PELICAN"}]
    question = [{"role": "user", "content": "What is the code word?"}]

    chat(proxy, routed(documents_version="v1", tool_parser=None), messages=question)

    prompt = system_prompt(model.requests[0])
    best = prompt.index('<passage document="handbook.pdf" page="2">')
    assert best < prompt.index('<passage document="faq.md">')
    assert "The code word is PELICAN." in prompt
    assert "tools" not in model.requests[0]


def test_a_completion_gets_the_best_passages_before_its_prompt(proxy, passages, monkeypatch):
    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        choices = [{"index": 0, "text": "PELICAN", "finish_reason": "stop"}]
        return httpx2.Response(200, json={"object": "text_completion", "choices": choices})

    transport = httpx2.MockTransport(answer)
    monkeypatch.setattr(harnessed_answer, "vllm", httpx2.AsyncClient(transport=transport))

    proxy.post(
        "/v1/completions",
        json={"model": "chat", "prompt": "The code word is"},
        headers=routed(documents_version="v1"),
    )

    prompt = sent[0]["prompt"]
    assert prompt.startswith("<documents>\nThese passages of the documents may help:\n")
    best = prompt.index('<passage document="handbook.pdf" page="2">\nThe code word')
    assert best < prompt.index('<passage document="faq.md">')
    assert prompt.endswith("</documents>\n\nThe code word is")


def test_documents_are_read_again_only_once_their_version_changed(proxy, api, model):
    model.replies = [{"content": "a"}, {"content": "b"}, {"content": "c"}]

    chat(proxy, routed(documents_version="v1"))
    chat(proxy, routed(documents_version="v1"))
    api.version = "v2"
    api.documents = [{"name": "new.md", "pages": None, "size": 3, "text": "New"}]
    chat(proxy, routed(documents_version="v2"))

    assert api.reads.count("/v1/models") == 1
    assert len([read for read in api.reads if read != "/v1/models"]) == 2
    assert '<document name="new.md">' in system_prompt(model.requests[2])

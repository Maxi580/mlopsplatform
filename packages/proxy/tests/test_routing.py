import asyncio
import json

import httpx2
import pytest

from mlp_core import config
from mlp_proxy import routing, server
from mlp_proxy.routing import Candidate, NoCandidate, Router, routed_decision

from .test_proxy import ANSWER, spans  # noqa: F401

DECISION_MODEL = {"url": "http://endpoint-decision-model.mlp.svc:8000", "model": "decision-model"}


def candidate(name, parameters, **facts) -> Candidate:
    found = {
        "name": name,
        "parameter_count": parameters,
        "tags": [],
        "notes": [],
        "tools": True,
        "max_model_len": 32768,
        "upstream": f"http://endpoint-{name}.mlp.svc:8000",
        "experiment": f"endpoint/{name}",
        "harnesses": "",
    }
    return Candidate(**{**found, **facts})


SQL = candidate("sql", 7_000_000_000, tags=["sql"])
SUPPORT = candidate("support", 14_000_000_000, tags=["german"], tools=False)
TINY = candidate("tiny", 600_000_000, max_model_len=1024)
CHAT = {"model": "auto", "messages": [{"role": "user", "content": "Write a query for revenue."}]}


def router(*candidates) -> Router:
    return Router("Route well.", DECISION_MODEL, list(candidates or (SQL, SUPPORT, TINY)))


def deciding(fitting, reason="It fits."):
    async def decide(request, found, candidates):
        return fitting, reason

    return decide


def decide(request=CHAT, found=None, decision=None):
    return asyncio.run(routed_decision(request, found or router(), decision or deciding([])))


def ranked(decision) -> list[str]:
    return [found.name for found in decision.ranked]


# Filter


def test_only_the_allowed_endpoints_are_candidates():
    decision = decide({**CHAT, "allowed_endpoints": ["sql", "tiny"]})

    assert decision.candidates == ["sql", "tiny"]


def test_a_request_with_tools_goes_only_to_endpoints_that_can_call_them():
    decision = decide({**CHAT, "tools": [{"type": "function", "function": {"name": "f"}}]})

    assert decision.candidates == ["sql", "tiny"]


def test_a_request_longer_than_an_endpoints_context_skips_it():
    long = {"role": "user", "content": "word " * 1000}

    decision = decide({**CHAT, "messages": [long], "max_tokens": 200})

    assert decision.candidates == ["sql", "support"]


@pytest.mark.parametrize(
    ("request_", "reason"),
    [
        ({**CHAT, "allowed_endpoints": ["nobody"]}, "allowed_endpoints"),
        ({**CHAT, "allowed_endpoints": ["support"], "tools": [{}]}, "tools"),
        ({**CHAT, "allowed_endpoints": ["tiny"], "max_tokens": 5000}, "tokens"),
    ],
)
def test_no_candidate_left_says_why(request_, reason):
    with pytest.raises(NoCandidate, match=reason):
        decide(request_)


def test_no_running_endpoint_leaves_no_candidate():
    with pytest.raises(NoCandidate, match="No Endpoint runs"):
        asyncio.run(routed_decision(CHAT, Router("", DECISION_MODEL, []), deciding([])))


# Policy


def test_the_largest_fitting_endpoint_wins_whatever_the_models_order():
    decision = decide(decision=deciding(["tiny", "support", "sql"]))

    assert ranked(decision) == ["support", "sql", "tiny"]
    assert decision.fitting == ["tiny", "support", "sql"]


def test_the_fitting_ones_come_before_larger_ones_that_dont_fit():
    decision = decide(decision=deciding(["tiny"], "Tiny knows it."))

    assert ranked(decision) == ["tiny", "support", "sql"]
    assert decision.reason == "Tiny knows it."


def test_an_empty_fitting_list_means_the_largest_candidate():
    assert ranked(decide(decision=deciding([])))[0] == "support"


def test_ties_go_to_the_models_order():
    twin = candidate("twin", SQL.parameter_count)

    decision = decide(found=router(SQL, twin), decision=deciding(["twin", "sql"]))

    assert ranked(decision) == ["twin", "sql"]


def test_names_that_are_no_candidate_are_ignored():
    decision = decide(decision=deciding(["gpt-5", "sql"]))

    assert ranked(decision)[0] == "sql"


def test_an_unknown_size_counts_as_smallest():
    unknown = candidate("unknown", None)

    decision = decide(found=router(unknown, TINY), decision=deciding(["unknown", "tiny"]))

    assert ranked(decision) == ["tiny", "unknown"]


# Fallback


def test_a_decision_model_that_fails_means_the_largest_candidate():
    async def broken(request, found, candidates):
        raise httpx2.ConnectError("refused")

    decision = decide(decision=broken)

    assert ranked(decision)[0] == "support"
    assert "Decision Model" in decision.reason


def test_a_decision_model_slower_than_its_timeout_means_the_largest_candidate(monkeypatch):
    monkeypatch.setattr(config, "DECISION_TIMEOUT", config.DECISION_TIMEOUT / 300)

    async def slow(request, found, candidates):
        await asyncio.sleep(1)
        return ["tiny"], "Too late."

    assert ranked(decide(decision=slow))[0] == "support"


def test_one_candidate_needs_no_decision_model():
    async def unused(request, found, candidates):
        raise AssertionError("The Decision Model was asked")

    assert ranked(decide(found=router(TINY), decision=unused)) == ["tiny"]


# Through the Endpoint Proxy


@pytest.fixture
def routed(monkeypatch):
    """The Router as the API names it, a Decision Model answering `decided`, and the Endpoints'
    vLLMs by host: an answer, or None for one that doesn't answer; records what each got."""
    found = {"router": router(SQL, SUPPORT), "decided": {"fitting": ["sql"], "reason": "SQL."}}
    found["answers"] = {"endpoint-sql.mlp.svc": ANSWER, "endpoint-support.mlp.svc": ANSWER}
    found["sent"], found["asked"] = [], []

    async def current_router():
        return found["router"]

    def decision_model(request: httpx2.Request) -> httpx2.Response:
        found["asked"].append(json.loads(request.content))
        content = json.dumps(found["decided"])
        return httpx2.Response(200, json={"choices": [{"message": {"content": content}}]})

    def vllm(request: httpx2.Request) -> httpx2.Response:
        found["sent"].append((request.url.host, json.loads(request.content)))
        answer = found["answers"][request.url.host]
        if answer is None:
            raise httpx2.ConnectError("refused", request=request)
        content = json.dumps({**answer, "model": json.loads(request.content)["model"]}).encode()
        headers = {"content-type": "application/json"}
        return httpx2.Response(200, stream=httpx2.ByteStream(content), headers=headers)

    monkeypatch.setattr(routing, "current_router", current_router)
    monkeypatch.setattr(
        routing, "client", httpx2.AsyncClient(transport=httpx2.MockTransport(decision_model))
    )
    monkeypatch.setattr(server, "client", httpx2.AsyncClient(transport=httpx2.MockTransport(vllm)))
    return found


def send(proxy, request=CHAT):
    return proxy.post(
        "/v1/chat/completions", json=request, headers={"X-Mlp-Upstream": config.PROXY_ROUTED}
    )


def test_a_routed_chat_is_answered_by_the_chosen_endpoint_which_the_answer_names(
    proxy,
    routed,
    spans,  # noqa: F811
):
    response = send(proxy, {**CHAT, "allowed_endpoints": ["sql", "support"]})

    assert response.status_code == 200, response.text
    assert response.json()["model"] == "sql"
    [(host, sent)] = routed["sent"]
    assert host == "endpoint-sql.mlp.svc"
    assert sent == {**CHAT, "model": "sql"}
    assert json.loads(response.headers[config.ROUTER_DECISION_HEADER]) == {
        "candidates": ["sql", "support"],
        "fitting": ["sql"],
        "chosen": "sql",
        "reason": "SQL.",
    }


def test_the_decision_model_reads_the_candidates_and_the_conversation_and_answers_json(
    proxy,
    routed,
    spans,  # noqa: F811
):
    routed["router"] = router(
        candidate("sql", 7_000_000_000, notes=[{"label": "Good at", "text": "Revenue"}]), SUPPORT
    )

    send(proxy)

    [asked] = routed["asked"]
    assert asked["model"] == "decision-model"
    system, user = asked["messages"]
    assert system == {"role": "system", "content": "Route well."}
    assert "sql (7.0B parameters)" in user["content"]
    assert "Good at: Revenue" in user["content"]
    assert "user: Write a query for revenue." in user["content"]
    names = asked["response_format"]["json_schema"]["schema"]["properties"]["fitting"]["items"]
    assert names == {"enum": ["sql", "support"]}


def test_the_conversation_the_decision_model_reads_is_its_most_recent_part(
    proxy,
    routed,
    spans,  # noqa: F811
    monkeypatch,
):
    monkeypatch.setattr(config, "DECISION_CONVERSATION_TOKENS", 10)
    messages = [{"role": "user", "content": "OLD " * 100}, {"role": "user", "content": "Newest."}]

    send(proxy, {**CHAT, "messages": messages})

    content = routed["asked"][0]["messages"][1]["content"]
    assert "Newest." in content and "OLD OLD OLD OLD OLD OLD OLD OLD OLD" not in content


def test_a_routed_chat_lands_in_the_chosen_endpoints_trace_with_its_decision(
    proxy,
    routed,
    spans,  # noqa: F811
):
    send(proxy)

    exporter, tracers = spans
    assert list(tracers) == ["endpoint/sql"]
    found = {span.name: span for span in exporter.get_finished_spans()}
    root, decision = found["endpoint_request"], found[config.ROUTER_DECISION_SPAN]
    assert root.attributes["mlflow.traceTag.source"] == "router"
    assert decision.parent.span_id == root.context.span_id
    assert json.loads(decision.attributes["mlflow.spanInputs"]) == {
        "candidates": ["sql", "support"]
    }
    assert json.loads(decision.attributes["mlflow.spanOutputs"]) == {
        "fitting": ["sql"],
        "chosen": "sql",
        "reason": "SQL.",
    }


def test_an_endpoint_that_doesnt_answer_falls_back_to_the_next_by_size(
    proxy,
    routed,
    spans,  # noqa: F811
):
    routed["decided"] = {"fitting": ["support", "sql"], "reason": "Both."}
    routed["answers"]["endpoint-support.mlp.svc"] = None

    response = send(proxy)

    assert response.status_code == 200
    assert response.json()["model"] == "sql"
    assert [host for host, _ in routed["sent"]] == [
        "endpoint-support.mlp.svc",
        "endpoint-sql.mlp.svc",
    ]
    assert json.loads(response.headers[config.ROUTER_DECISION_HEADER])["chosen"] == "sql"


def test_no_fitting_candidate_is_not_found_with_the_reason(proxy, routed, spans):  # noqa: F811
    response = send(proxy, {**CHAT, "allowed_endpoints": ["nobody"]})

    assert response.status_code == 404
    assert "allowed_endpoints" in response.json()["error"]["message"]
    assert routed["sent"] == []


def test_the_router_answers_chat_completions_only(proxy, routed, spans):  # noqa: F811
    response = proxy.get("/v1/models", headers={"X-Mlp-Upstream": config.PROXY_ROUTED})

    assert response.status_code == 404

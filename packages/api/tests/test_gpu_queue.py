from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
from kubernetes.client.exceptions import ApiException

from mlp_api import gpu_turns
from mlp_api.finetuning.pipelines.kubeflow import KubeflowRun
from mlp_api.finetuning.pipelines.reconciler import reconcile_pipelines
from mlp_api.gpu_turns import move_gpu_queue
from mlp_api.serving.endpoints.lifecycle import reconcile_endpoints, start_endpoint
from mlp_core import api_paths
from mlp_core.endpoint_spec import EndpointSpec

from .test_distill_stage import distilling, prompts  # noqa: F401
from .test_endpoints import (  # noqa: F401
    PINNED_QWEN,
    endpoints,
    qwen_on_the_hub,
    restart,
    start,
    stop,
)
from .test_pipeline_request import pipeline_request
from .test_pipelines import cancel, pipelines, submittable, validate  # noqa: F401

pytestmark = pytest.mark.usefixtures("submittable", "qwen_on_the_hub")

RUNNING = "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{{}} {}\n"


class Platform:
    """The API on a fake clock, whose every round also checks that training and serving never
    hold the GPU at once."""

    def __init__(self, api, cluster):
        self.api, self.cluster = api, cluster
        self.now = datetime.now(UTC)

    def submit(self, name="qwen-sft", request=None) -> int:
        submission = {"request": {**(request or pipeline_request()), "name": name}}
        response = self.api.post(api_paths.PIPELINES, json=submission)
        assert response.status_code == 202, response.text
        return response.json()["id"]

    def round(self, times=1, seconds=10) -> None:
        for _ in range(times):
            self.now += timedelta(seconds=seconds)
            reconcile_pipelines(self.api.app.state)
            runs = len(self.cluster.runs)
            serving = self.cluster.gpu_pods()
            move_gpu_queue(self.api.app.state, self.now)
            if len(self.cluster.runs) > runs:
                assert self.cluster.gpu_pods() == [], f"{serving} held the GPU as a run started"
                self.cluster.busy_gpu_pods = ["step"]
            reconcile_endpoints(self.api.app.state)
            assert not ({"step"} & set(self.cluster.gpu_pods()) and self.serving())
            states = [self.cluster.endpoint_state(name) for name in self.serving()]
            assert len(states) - states.count("running") <= 1, "two vLLMs load at once"

    def serving(self) -> list[str]:
        return [name for name, found in self.cluster.endpoints.items() if "deployment" in found]

    def serve(self, *names) -> None:
        """Endpoints that run."""
        for name in names:
            assert start(self.api, name=name).status_code == 201
            self.cluster.endpoint_states[name] = "running"
            self.cluster.metrics[name] = RUNNING.format(0)
            reconcile_endpoints(self.api.app.state)

    def finish(self, state="SUCCEEDED") -> None:
        """The newest run finishes and its pod goes."""
        run_id = list(self.cluster.runs)[-1]
        self.cluster.runs[run_id] = KubeflowRun(state, None)
        self.cluster.busy_gpu_pods = []

    def endpoint_statuses(self) -> dict[str, str]:
        return {found["name"]: found["status"] for found in endpoints(self.api)}

    def pipeline_statuses(self) -> dict[int, str]:
        return {found["id"]: found["status"] for found in pipelines(self.api)}

    def gpu(self) -> dict:
        response = self.api.get(api_paths.GPU)
        assert response.status_code == 200, response.text
        return response.json()

    def restart(self) -> None:
        """A new API process, with nothing but the database and the cluster as they were."""
        state = self.api.app.state
        names = ("hugging_face", "object_store", "model_registry", "runner")
        fakes = {name: getattr(state, name) for name in names}
        self.api.__exit__(None, None, None)
        self.api.__enter__()
        for name, fake in fakes.items():
            setattr(state, name, fake)
        state.cluster = state.kubeflow = state.model_servers = self.cluster


@pytest.fixture
def platform(logged_in_api, cluster):
    return Platform(logged_in_api, cluster)


@pytest.fixture
def distill_by_api(prompts) -> dict:  # noqa: F811
    """A submission whose Teacher answers through an external API, so no step needs the GPU."""
    request = distilling(teacher="gpt-4.1", api_url="https://api.openai.com/v1")
    return {"request": request, "secrets": {"teacher_api_key": "sk-teacher"}}


def test_a_pipeline_pauses_the_endpoints_trains_and_brings_them_back_one_by_one(platform):
    platform.serve("chat", "code")

    pipeline_id = platform.submit()
    assert platform.pipeline_statuses() == {pipeline_id: "waiting for GPU"}
    platform.round()
    assert platform.endpoint_statuses() == {"chat": "paused", "code": "paused"}
    assert platform.gpu()["state"] == "freeing_gpu"

    platform.round()
    assert (platform.serving(), platform.pipeline_statuses()) == ([], {pipeline_id: "pending"})
    assert platform.gpu()["state"] == "running"

    platform.finish()
    platform.round()
    assert platform.endpoint_statuses() == {"chat": "pending", "code": "paused"}
    assert platform.gpu()["state"] == "restoring_endpoints"
    platform.round()
    assert platform.serving() == ["chat"]

    platform.cluster.endpoint_states["chat"] = "running"
    platform.round(2)
    assert platform.endpoint_statuses() == {"chat": "running", "code": "pending"}
    platform.cluster.endpoint_states["code"] = "running"
    platform.round(2)
    assert platform.endpoint_statuses() == {"chat": "running", "code": "running"}
    assert platform.gpu()["state"] is None


def test_waiting_pipelines_run_in_order_of_arrival_before_the_endpoints_come_back(platform):
    platform.serve("chat")
    first, second, third = (platform.submit(name) for name in ("one", "two", "three"))
    assert [found["position"] for found in pipelines(platform.api)] == [3, 2, 1]

    platform.round(2)
    for running, waiting in ((first, [second, third]), (second, [third]), (third, [])):
        assert platform.gpu()["pipeline"]["id"] == running
        assert [found["id"] for found in platform.gpu()["queue"]] == waiting
        assert platform.endpoint_statuses() == {"chat": "paused"}
        platform.finish()
        platform.round()

    assert list(platform.cluster.run_ids) == ["one-1", "two-2", "three-3"]
    assert platform.endpoint_statuses() == {"chat": "pending"}


def test_a_failed_pipeline_does_not_block_the_next(platform):
    first, second = platform.submit("one"), platform.submit("two")
    platform.round()

    platform.finish("FAILED")
    platform.round()

    assert platform.pipeline_statuses() == {first: "failed", second: "pending"}


def test_a_pipeline_kubeflow_refuses_ends_its_turn(platform, monkeypatch):
    def refuse(display_name, pipeline_spec):
        raise ConnectionError("ml-pipeline unreachable")

    platform.serve("chat")
    with monkeypatch.context() as refusing:
        refusing.setattr(platform.cluster, "submit_run", refuse)
        platform.submit()
        platform.round(3)

    [found] = pipelines(platform.api)
    assert found["status"] == "failed"
    assert "ml-pipeline unreachable" in found["failure"]
    assert platform.endpoint_statuses() == {"chat": "pending"}


def test_cancelling_a_waiting_pipeline_removes_it_from_the_line(platform):
    first, second, third = (platform.submit(name) for name in ("one", "two", "three"))
    platform.round()

    assert cancel(platform.api, second).status_code == 200

    assert [found["id"] for found in platform.gpu()["queue"]] == [third]
    assert f"pipeline-{second}" not in platform.cluster.secrets
    platform.finish()
    platform.round()
    assert platform.pipeline_statuses() == {
        first: "succeeded",
        second: "cancelled",
        third: "pending",
    }


def test_cancelling_while_the_gpu_is_freed_starts_no_run_and_restores_the_endpoints(platform):
    platform.serve("chat")
    pipeline_id = platform.submit()
    platform.round()

    assert cancel(platform.api, pipeline_id).status_code == 200
    # Its vLLM's pod takes a while to go.
    platform.cluster.busy_gpu_pods = ["endpoint-chat-leaving"]
    platform.round(3)
    assert platform.serving() == []
    platform.cluster.busy_gpu_pods = []
    platform.round(2)

    assert platform.cluster.runs == {}
    assert platform.endpoint_statuses() == {"chat": "pending"}


def test_a_run_submitted_while_its_pipeline_is_cancelled_is_stopped(platform, monkeypatch):
    pipeline_id = platform.submit()
    submit_run = platform.cluster.submit_run

    def submit_while_cancelling(display_name, pipeline_spec):
        cancel(platform.api, pipeline_id)
        return submit_run(display_name, pipeline_spec)

    monkeypatch.setattr(platform.cluster, "submit_run", submit_while_cancelling)
    platform.round(2)

    assert platform.cluster.terminated == ["run-1"]
    assert platform.pipeline_statuses() == {pipeline_id: "cancelled"}


def test_a_run_kubeflow_takes_but_answers_too_late_is_stopped_before_the_endpoints_come_back(
    platform, monkeypatch
):
    submit_run = platform.cluster.submit_run

    def answer_too_late(display_name, pipeline_spec):
        submit_run(display_name, pipeline_spec)
        raise TimeoutError("ml-pipeline timed out")

    platform.serve("chat")
    platform.submit()
    monkeypatch.setattr(platform.cluster, "submit_run", answer_too_late)
    platform.round(3)
    assert (platform.cluster.terminated, platform.serving()) == (["run-1"], [])

    platform.cluster.busy_gpu_pods = []
    platform.round()
    assert platform.serving() == ["chat"]


def test_a_run_submitted_for_a_cancelled_pipeline_just_before_a_restart_is_stopped(
    platform, monkeypatch
):
    pipeline_id = platform.submit()
    submit_run = platform.cluster.submit_run

    def submit_cancel_and_stop(display_name, pipeline_spec):
        submit_run(display_name, pipeline_spec)
        cancel(platform.api, pipeline_id)
        raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(platform.cluster, "submit_run", submit_cancel_and_stop)
        with pytest.raises(KeyboardInterrupt):
            platform.round()
    platform.restart()
    platform.round(2)

    assert platform.cluster.terminated == ["run-1"]


@pytest.mark.parametrize("metrics", [{"chat": RUNNING.format(2)}, {}])
def test_requests_that_run_or_may_run_are_waited_for_at_most_a_minute(platform, metrics):
    platform.serve("chat")
    platform.cluster.metrics = metrics
    platform.submit()

    platform.round(6)
    assert platform.serving() == ["chat"]
    platform.round()

    assert platform.serving() == []


def test_the_vllm_stops_once_no_request_runs(platform):
    platform.serve("chat")
    platform.cluster.metrics["chat"] = RUNNING.format(1)
    platform.submit()
    platform.round(2)
    assert platform.serving() == ["chat"]

    platform.cluster.metrics["chat"] = RUNNING.format(0)
    platform.round()

    assert platform.serving() == []


def test_no_run_starts_while_a_pod_wont_go_away(platform):
    platform.serve("chat")
    platform.cluster.busy_gpu_pods = ["endpoint-chat-stuck"]
    platform.submit()

    platform.round(20)
    assert (platform.cluster.runs, platform.gpu()["state"]) == ({}, "freeing_gpu")

    platform.cluster.busy_gpu_pods = []
    platform.round()
    assert len(platform.cluster.runs) == 1


def test_nothing_starts_while_a_finished_pipelines_pod_wont_go_away(platform):
    platform.serve("chat")
    platform.submit("one")
    platform.submit("two")
    platform.round(2)
    platform.finish()
    platform.cluster.busy_gpu_pods = ["step-stuck"]

    platform.round(20)

    assert (len(platform.cluster.runs), platform.serving()) == (1, [])


def train_past_the_endpoints(platform, *names) -> None:
    """The Endpoints ran, were paused for a Pipeline, and the first one is starting again."""
    platform.serve(*names)
    platform.submit()
    platform.round(2)
    platform.finish()
    platform.round()


def test_an_endpoint_that_crashes_on_its_way_back_is_failed_and_the_next_one_starts(platform):
    train_past_the_endpoints(platform, "chat", "code")

    platform.cluster.endpoint_states["chat"] = "crashing"
    platform.cluster.logs["chat"] = "CUDA out of memory"
    platform.round(2)

    # Its retries would load beside the next one.
    assert platform.serving() == ["code"]
    assert platform.endpoint_statuses() == {"chat": "failed", "code": "pending"}
    assert "Out of GPU memory" in endpoints(platform.api)[1]["failure"]


def test_an_endpoint_that_never_gets_ready_is_failed_after_an_hour(platform):
    train_past_the_endpoints(platform, "chat", "code")

    platform.round(seconds=3500)
    assert platform.endpoint_statuses() == {"chat": "pending", "code": "paused"}
    platform.round(seconds=200)

    assert platform.endpoint_statuses() == {"chat": "failed", "code": "pending"}
    assert platform.serving() == ["code"]


def test_the_next_endpoint_waits_until_the_pod_of_the_one_before_is_gone(platform):
    train_past_the_endpoints(platform, "chat", "code")

    platform.cluster.busy_gpu_pods = ["endpoint-chat-leaving"]
    platform.round(seconds=3700)
    platform.round(3)
    assert platform.endpoint_statuses() == {"chat": "failed", "code": "paused"}
    platform.cluster.busy_gpu_pods = []
    platform.round()

    assert platform.serving() == ["code"]


def test_the_next_endpoint_waits_for_one_that_waits_for_the_gpu(platform):
    train_past_the_endpoints(platform, "chat", "code")

    platform.cluster.endpoint_states["chat"] = "waiting for GPU"
    platform.round(3)

    assert platform.serving() == ["chat"]


def test_endpoints_started_together_load_one_after_another(platform):
    start(platform.api, name="chat")
    assert start(platform.api, name="code").json()["status"] == "paused"
    platform.round(2)
    assert platform.serving() == ["chat"]

    platform.cluster.endpoint_states["chat"] = "running"
    platform.round(2)

    assert platform.endpoint_statuses() == {"chat": "running", "code": "pending"}


def test_an_endpoint_kubernetes_refuses_to_bring_back_is_failed(platform, monkeypatch):
    platform.serve("chat", "code")
    platform.submit()
    platform.round(2)
    platform.finish()
    start_model_server = platform.cluster.start_model_server

    def refuse_chat(deployment):
        if deployment["metadata"]["name"] == "endpoint-chat":
            raise ApiException(status=403, reason="quota exceeded")
        start_model_server(deployment)

    monkeypatch.setattr(platform.cluster, "start_model_server", refuse_chat)
    platform.round(2)

    assert platform.endpoint_statuses() == {"chat": "failed", "code": "pending"}
    assert "quota exceeded" in endpoints(platform.api)[1]["failure"]


def test_a_pipeline_submitted_while_the_endpoints_come_back_goes_first(platform):
    train_past_the_endpoints(platform, "chat", "code")

    platform.submit("two")
    platform.round(2)

    assert (platform.serving(), len(platform.cluster.runs)) == ([], 2)
    assert platform.endpoint_statuses() == {"chat": "paused", "code": "paused"}


def test_an_endpoint_started_or_restarted_while_training_waits_for_its_turn(platform):
    start(platform.api, name="old")
    stop(platform.api, "old")
    platform.submit()
    platform.round()

    assert start(platform.api, name="new").json()["status"] == "paused"
    assert restart(platform.api, "old").json()["status"] == "paused"
    assert restart(platform.api, "old").status_code == 409
    assert platform.serving() == []

    platform.finish()
    platform.round()
    assert platform.endpoint_statuses() == {"old": "pending", "new": "paused"}


def test_an_endpoint_stopped_while_training_stays_stopped(platform):
    platform.serve("chat", "code")
    platform.submit()
    platform.round(2)

    assert stop(platform.api, "chat").status_code == 200
    platform.finish()
    platform.round()

    assert platform.endpoint_statuses() == {"chat": "stopped", "code": "pending"}


def test_a_pipeline_without_gpu_steps_starts_at_once_and_pauses_nothing(platform, distill_by_api):
    platform.serve("chat")

    validated = platform.api.post(api_paths.VALIDATE_PIPELINE, json=distill_by_api)
    assert validated.json()["gpu"] is None
    assert platform.api.post(api_paths.PIPELINES, json=distill_by_api).status_code == 202
    assert len(platform.cluster.runs) == 1
    platform.round(3)

    assert platform.endpoint_statuses() == {"chat": "running"}


# Kubeflow runs one Pipeline at a time, so pausing any earlier would only make Endpoints wait.
def test_the_endpoints_serve_until_a_pipeline_without_gpu_steps_finished(platform, distill_by_api):
    platform.serve("chat")
    platform.api.post(api_paths.PIPELINES, json=distill_by_api)
    platform.submit()

    platform.round(3)
    assert platform.endpoint_statuses() == {"chat": "running"}
    platform.finish()
    platform.round()

    assert platform.endpoint_statuses() == {"chat": "paused"}


@pytest.mark.parametrize("restarts_after", range(7))
def test_the_queue_goes_on_after_an_api_restart_in_every_state(platform, restarts_after):
    platform.serve("chat", "code")
    first, second = platform.submit("one"), platform.submit("two")
    states = []
    for round_number in range(12):
        if round_number == restarts_after:
            platform.restart()
        platform.round()
        states.append(platform.gpu()["state"])
        if states[-1] == "running":
            platform.finish()
        for name in platform.serving():
            platform.cluster.endpoint_states[name] = "running"

    # Both ran once, in order, before the Endpoints came back.
    assert list(dict.fromkeys(states)) == ["freeing_gpu", "running", "restoring_endpoints", None]
    assert list(platform.cluster.run_ids) == ["one-1", "two-2"]
    assert len(platform.cluster.runs) == 2
    assert platform.pipeline_statuses() == {first: "succeeded", second: "succeeded"}
    assert platform.endpoint_statuses() == {"chat": "running", "code": "running"}


def test_the_endpoints_stay_paused_while_a_pipeline_waits_for_one_without_gpu_steps(
    platform, distill_by_api
):
    platform.serve("chat")
    platform.submit("one")
    platform.round(2)
    first_run = list(platform.cluster.runs)[-1]
    platform.api.post(api_paths.PIPELINES, json=distill_by_api)
    platform.submit("two")

    platform.cluster.runs[first_run] = KubeflowRun("SUCCEEDED", None)
    platform.cluster.busy_gpu_pods = []
    platform.round(3)
    assert platform.endpoint_statuses() == {"chat": "paused"}
    platform.finish()
    platform.round(2)

    assert platform.gpu()["pipeline"]["name"] == "two"


def test_an_endpoint_whose_start_an_api_restart_cut_short_comes_up_complete(platform, monkeypatch):
    def stop_here(manifests):
        raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(platform.cluster, "create_endpoint", stop_here)
        with pytest.raises(KeyboardInterrupt):
            start_endpoint(platform.api.app.state, "chat", EndpointSpec(model=PINNED_QWEN))
    platform.restart()
    platform.round()

    assert set(platform.cluster.endpoints["chat"]) == {"service", "route", "deployment"}
    assert platform.endpoint_statuses() == {"chat": "pending"}


def test_a_waiting_pipeline_keeps_its_place_and_secret_across_a_restart(platform):
    platform.submit("one")
    platform.round()
    second = platform.submit("two")

    platform.restart()
    platform.round()

    assert platform.pipeline_statuses()[second] == "waiting for GPU"
    assert [found["id"] for found in platform.gpu()["queue"]] == [second]
    assert f"pipeline-{second}" in platform.cluster.secrets


def test_a_run_submitted_just_before_a_restart_is_not_submitted_twice(platform, monkeypatch):
    submit_run = platform.cluster.submit_run

    def submit_and_stop(display_name, pipeline_spec):
        submit_run(display_name, pipeline_spec)
        raise KeyboardInterrupt

    pipeline_id = platform.submit()
    with monkeypatch.context() as stopping:
        stopping.setattr(platform.cluster, "submit_run", submit_and_stop)
        with pytest.raises(KeyboardInterrupt):
            platform.round()
    # Its step holds the GPU already.
    platform.cluster.busy_gpu_pods = ["step"]

    platform.restart()
    platform.round()

    assert len(platform.cluster.runs) == 1
    assert platform.gpu()["state"] == "running"
    [found] = pipelines(platform.api)
    assert (found["id"], found["status"]) == (pipeline_id, "pending")
    assert found["kubeflow_run_url"].endswith("run-1")


def test_an_endpoint_created_just_before_a_restart_still_comes_back(platform, monkeypatch):
    platform.serve("chat")
    platform.submit()
    platform.round(2)
    platform.finish()
    start_model_server = platform.cluster.start_model_server

    def start_and_stop(deployment):
        start_model_server(deployment)
        raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(platform.cluster, "start_model_server", start_and_stop)
        with pytest.raises(KeyboardInterrupt):
            platform.round()

    platform.restart()
    platform.round()

    assert platform.endpoint_statuses() == {"chat": "pending"}


def test_validating_names_the_endpoints_it_pauses_and_the_place_in_line(platform):
    platform.serve("chat", "old")
    stop(platform.api, "old")

    assert validate(platform.api, pipeline_request()).json()["gpu"] == {
        "pauses": ["chat"],
        "position": 1,
    }
    platform.submit()
    assert validate(platform.api, pipeline_request()).json()["gpu"]["position"] == 2


def test_the_gpu_says_what_holds_it_who_waits_and_which_endpoints_are_paused(platform):
    platform.serve("chat")
    assert platform.gpu() == {
        "state": None,
        "pipeline": None,
        "endpoints": ["chat"],
        "queue": [],
        "paused_endpoints": [],
        "recommended_max": 0.85,
    }

    first, second = platform.submit("one"), platform.submit("two")
    platform.round(2)

    assert platform.gpu() == {
        "state": "running",
        "pipeline": {"id": first, "name": "one"},
        "endpoints": [],
        "queue": [{"id": second, "name": "two", "position": 1}],
        "paused_endpoints": ["chat"],
        "recommended_max": 0.85,
    }


def test_the_gpu_requires_login(api):
    api.cookies.clear()

    assert api.get(api_paths.GPU).status_code == 401


def ask(api, found: dict, path="chat/completions"):
    """Traefik's key check of a request to the Endpoint."""
    uri = found["url"].split("platform.test")[1] + "/" + path
    headers = {"authorization": f"Bearer {found['key']}", "x-forwarded-uri": uri}
    return api.get(api_paths.VERIFY_ENDPOINT_KEY, headers=headers)


def test_a_paused_endpoint_answers_503_and_when_to_ask_again(platform):
    platform.serve("chat")
    platform.submit()
    platform.round()
    [found] = endpoints(platform.api)

    response = ask(platform.api, found)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"
    assert "paused for training" in response.json()["detail"]
    assert ask(platform.api, {**found, "key": "wrong"}).status_code == 401
    # Its earlier answers can be rated, as the API takes the feedback.
    assert ask(platform.api, found, "feedback").status_code == 200


def test_only_one_process_moves_the_queue(platform, monkeypatch):
    platform.submit()

    @contextmanager
    def held_elsewhere(engine):
        yield False

    monkeypatch.setattr(gpu_turns, "gpu_queue_lock", held_elsewhere)
    platform.round()

    assert platform.cluster.runs == {}

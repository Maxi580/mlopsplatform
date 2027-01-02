import json
from types import SimpleNamespace
from urllib.parse import urlencode

import httpx2 as httpx
import pytest
from kubernetes import client
from kubernetes.client.exceptions import ApiException

from mlp_api.finetuning.pipelines.kubeflow import Kubeflow
from mlp_api.gpu.cluster import Cluster
from mlp_api.serving.endpoints.model_servers import ModelServers
from mlp_core import config

from .conftest import FakeCluster


def with_kubernetes(kind, request):
    """The Cluster, Kubeflow or ModelServers whose Kubernetes client sends through `request`."""
    cluster = kind.__new__(kind)
    cluster.kubeflow_namespace, cluster.platform_namespace = "kubeflow", "mlp"
    cluster.environment = FakeCluster.environment
    cluster.gpu_reporter_port = "8020"
    cluster.kubernetes_client = client.ApiClient(
        client.Configuration(host="http://kubernetes.test")
    )
    cluster.kubernetes_client.request = request
    return cluster


def kubernetes_requests(kind, cluster_call) -> list[tuple[str, str]]:
    """The method and path, with its query, of each request the real Kubernetes client sends."""
    requests = []

    def request(method, url, query_params=None, **_):
        query = f"?{urlencode(query_params)}" if query_params else ""
        requests.append((method, url.removeprefix("http://kubernetes.test") + query))
        return SimpleNamespace(status=200, data=b'{"items": []}', getheaders=lambda: {})

    cluster = with_kubernetes(kind, request)
    cluster_call(cluster)
    return requests


def test_an_endpoint_starts_with_its_service_and_route_and_then_its_deployment():
    manifests = {"deployment": {}, "service": {}, "route": {}}

    def start(cluster):
        cluster.create_endpoint(manifests)
        cluster.start_model_server(manifests["deployment"])

    assert kubernetes_requests(ModelServers, start) == [
        ("POST", "/api/v1/namespaces/mlp/services"),
        ("POST", "/apis/traefik.io/v1alpha1/namespaces/mlp/ingressroutes"),
        ("POST", "/apis/apps/v1/namespaces/mlp/deployments"),
    ]


def test_a_pause_deletes_only_the_deployment():
    requests = kubernetes_requests(ModelServers, lambda cluster: cluster.stop_model_server("chat"))

    assert requests == [("DELETE", "/apis/apps/v1/namespaces/mlp/deployments/endpoint-chat")]


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (lambda cluster: cluster.create_endpoint({"service": {}, "route": {}}), 409),
        (lambda cluster: cluster.start_model_server({}), 409),
        (lambda cluster: cluster.stop_model_server("chat"), 404),
    ],
)
def test_an_object_already_created_or_deleted_is_fine_but_nothing_else(call, expected):
    def refusing(status):
        def request(method, url, **_):
            raise ApiException(status=status)

        return with_kubernetes(ModelServers, request)

    call(refusing(expected))
    with pytest.raises(ApiException):
        call(refusing(500))


def test_an_endpoint_stops_by_deleting_its_deployment_service_and_route():
    requests = kubernetes_requests(ModelServers, lambda cluster: cluster.delete_endpoint("chat"))

    assert requests == [
        ("DELETE", "/apis/apps/v1/namespaces/mlp/deployments/endpoint-chat"),
        ("DELETE", "/api/v1/namespaces/mlp/services/endpoint-chat"),
        ("DELETE", "/apis/traefik.io/v1alpha1/namespaces/mlp/ingressroutes/endpoint-chat"),
    ]


def pod(name: str, node: str | None = "host", ip: str = "10.0.0.1", limits=None) -> dict:
    container = {"name": "main", "resources": {"limits": limits or {}}}
    return {
        "metadata": {"name": name},
        "spec": {"nodeName": node, "containers": [container]},
        "status": {"phase": "Running", "podIP": ip},
    }


def cluster_with_pods(pods_by_namespace: dict[str, list[dict]]) -> Cluster:
    def request(method, url, **_):
        namespace = url.split("/namespaces/")[1].split("/")[0]
        found = {"items": pods_by_namespace.get(namespace, [])}
        return SimpleNamespace(status=200, data=json.dumps(found).encode(), getheaders=lambda: {})

    return with_kubernetes(Cluster, request)


def test_every_pod_that_asks_for_the_gpu_counts_scheduled_or_not():
    gpu = {"nvidia.com/gpu": "6"}
    cluster = cluster_with_pods(
        {
            "kubeflow": [pod("step", limits=gpu), pod("fetch")],
            "mlp": [pod("endpoint-chat", limits=gpu), pod("waiting", node=None, limits=gpu)],
        }
    )

    assert cluster.gpu_pods() == ["step", "endpoint-chat", "waiting"]


def test_only_pods_that_havent_finished_are_asked_for():
    requests = kubernetes_requests(Cluster, lambda cluster: cluster.gpu_pods())

    selector = "fieldSelector=status.phase%21%3DSucceeded%2Cstatus.phase%21%3DFailed"
    assert requests == [
        ("GET", f"/api/v1/namespaces/kubeflow/pods?{selector}"),
        ("GET", f"/api/v1/namespaces/mlp/pods?{selector}"),
    ]


def test_a_machine_whose_reporter_does_not_answer_is_skipped(monkeypatch):
    cluster = cluster_with_pods(
        {
            "mlp": [
                pod("reporter-1", "host", "10.0.0.1"),
                pod("reporter-2", "joined", "10.0.0.2"),
                pod("reporter-3", "broken", "10.0.0.3"),
            ]
        }
    )
    readings = [{"index": 0}]

    def get(url, timeout):
        request = httpx.Request("GET", url)
        if "10.0.0.1:8020" in url:
            return httpx.Response(200, json=readings, request=request)
        if "10.0.0.3:8020" in url:
            return httpx.Response(500, request=request)
        raise httpx.ConnectTimeout("no route to host")

    monkeypatch.setattr(httpx, "get", get)

    assert cluster.machine_gpu_readings() == {"host": readings}


def test_only_running_reporters_are_read():
    requests = kubernetes_requests(Cluster, lambda cluster: cluster.machine_gpu_readings())

    assert requests == [
        (
            "GET",
            "/api/v1/namespaces/mlp/pods?"
            "fieldSelector=status.phase%3DRunning&labelSelector=app%3Dgpu-reporter",
        )
    ]


def test_a_run_is_found_by_its_name():
    asked = []

    def answer(request):
        asked.append(json.loads(request.url.params["filter"]))
        name = asked[-1]["predicates"][0]["string_value"]
        found = {"runs": [{"run_id": "run-7"}], "total_size": 1} if name == "qwen-7" else {}
        return httpx.Response(200, json=found)

    kubeflow = Kubeflow.__new__(Kubeflow)
    kubeflow.kubeflow = httpx.Client(
        base_url="http://kfp.test/apis/v2beta1", transport=httpx.MockTransport(answer)
    )

    assert kubeflow.find_run_id("qwen-7") == "run-7"
    assert kubeflow.find_run_id("qwen-8") is None
    predicate = {"operation": "EQUALS", "key": "display_name", "string_value": "qwen-7"}
    assert asked[0] == {"predicates": [predicate]}


UNSCHEDULABLE = {
    "type": "PodScheduled",
    "status": "False",
    "reason": "Unschedulable",
    "message": "0/1 nodes are available: 1 Insufficient nvidia.com/gpu.",
}
READY = {"type": "Ready", "status": "True"}
BACKING_OFF = {"waiting": {"reason": "CrashLoopBackOff"}}
DEPLOYMENT_CREATED = "2026-11-05T12:00:00Z"


def container(name="vllm", state=None, restarts=0) -> dict:
    return {
        "name": name,
        "image": "vllm",
        "imageID": "vllm@sha",
        "ready": False,
        "restartCount": restarts,
        "state": state or {"running": {}},
    }


def log_answer(log: bytes | None) -> SimpleNamespace:
    """The log, or the 404 the real client raises once Kubernetes no longer has it."""
    if log is None:
        raise ApiException(status=404)
    return SimpleNamespace(status=200, data=log, getheaders=lambda: {})


def endpoint_cluster(
    conditions=(), containers=(), init_containers=(), logs=None, pod_created=DEPLOYMENT_CREATED
) -> ModelServers:
    """The Deployment, one pod as given, and logs by (container, previous)."""
    deployment = {
        "metadata": {"creationTimestamp": DEPLOYMENT_CREATED},
        "spec": {"selector": {}, "template": {}},
    }
    pod = {
        "metadata": {"name": "endpoint-chat-1", "creationTimestamp": pod_created},
        "status": {
            "conditions": list(conditions),
            "containerStatuses": list(containers),
            "initContainerStatuses": list(init_containers),
        },
    }

    def request(method, url, query_params=None, **_):
        if url.endswith("/log"):
            query = dict(query_params)
            return log_answer((logs or {}).get((query["container"], query["previous"])))
        found = deployment if "/deployments/" in url else {"items": [pod]}
        return SimpleNamespace(status=200, data=json.dumps(found).encode(), getheaders=lambda: {})

    return with_kubernetes(ModelServers, request)


def test_an_endpoint_the_scheduler_finds_no_gpu_for_is_waiting_for_a_gpu():
    cluster = endpoint_cluster(conditions=[UNSCHEDULABLE])

    assert cluster.endpoint_state("chat") == "waiting for GPU"


def test_an_endpoint_unschedulable_for_another_reason_is_pending():
    other = {**UNSCHEDULABLE, "message": "0/1 nodes are available: 1 node is cordoned."}

    assert endpoint_cluster(conditions=[other]).endpoint_state("chat") == "pending"


def test_an_endpoint_with_its_gpu_share_that_is_loading_is_pending():
    assert endpoint_cluster(containers=[container()]).endpoint_state("chat") == "pending"


def test_an_endpoint_restarted_by_a_reboot_does_not_count_as_crashing():
    assert endpoint_cluster(containers=[container(restarts=1)]).endpoint_state("chat") == "pending"


def test_a_ready_endpoint_that_restarted_is_running():
    cluster = endpoint_cluster(conditions=[READY], containers=[container(restarts=3)])

    assert cluster.endpoint_state("chat") == "running"


@pytest.mark.parametrize("failing", ["containers", "init_containers"])
def test_an_endpoint_kubernetes_backs_off_restarting_is_crashing(failing):
    cluster = endpoint_cluster(**{failing: [container(state=BACKING_OFF, restarts=3)]})

    assert cluster.endpoint_state("chat") == config.ENDPOINT_CRASHING


# Deleting a Deployment leaves its pods to be cleaned up a moment later.
def test_a_pod_left_over_from_before_a_restart_doesnt_count():
    cluster = endpoint_cluster(
        containers=[container(state=BACKING_OFF, restarts=3)],
        pod_created="2026-11-05T11:00:00Z",
    )

    assert cluster.endpoint_state("chat") == "pending"


def test_a_crashed_endpoints_log_has_every_container_oldest_attempt_first():
    cluster = endpoint_cluster(
        init_containers=[container("fetch")],
        containers=[container(state=BACKING_OFF, restarts=2)],
        logs={
            ("fetch", False): b"fetched",
            ("vllm", True): b"attempt 1",
            ("vllm", False): b"attempt 2",
        },
    )

    log = cluster.endpoint_logs("chat")

    assert log.index("fetched") < log.index("attempt 1") < log.index("attempt 2")


def test_an_attempt_kubernetes_answers_twice_while_backing_off_is_logged_once():
    cluster = endpoint_cluster(
        containers=[container(state=BACKING_OFF, restarts=2)],
        logs={("vllm", True): b"the crash", ("vllm", False): b"the crash"},
    )

    assert cluster.endpoint_logs("chat").count("the crash") == 1


def test_logs_kubernetes_no_longer_has_are_left_out():
    cluster = endpoint_cluster(containers=[container(state=BACKING_OFF, restarts=2)])

    assert cluster.endpoint_logs("chat") == ""


def test_a_log_that_is_not_utf8_is_still_read():
    cluster = endpoint_cluster(
        containers=[container(state=BACKING_OFF, restarts=2)],
        logs={("vllm", False): b"caf\xe9 crashed"},
    )

    assert "crashed" in cluster.endpoint_logs("chat")


def run_with_failed_pods(pods: list[dict], logs: dict[str, bytes]) -> Kubeflow:
    """A cluster whose run has the Failed pods, with `main` logs by pod name."""

    def request(method, url, **_):
        if url.endswith("/log"):
            return log_answer(logs.get(url.split("/")[-2]))
        answer = json.dumps({"items": pods}).encode()
        return SimpleNamespace(status=200, data=answer, getheaders=lambda: {})

    return with_kubernetes(Kubeflow, request)


def failed_pod(name: str, created: str) -> dict:
    return {"metadata": {"name": name, "creationTimestamp": created}}


def test_a_failed_run_is_explained_by_the_log_of_its_first_failed_step():
    pods = [
        failed_pod("later", "2026-10-02T12:05:00Z"),
        failed_pod("first", "2026-10-02T12:00:00Z"),
    ]
    logs = {"first": b"the cause", "later": b"a consequence"}

    assert run_with_failed_pods(pods, logs).failed_step_log("run-1") == "the cause"


@pytest.mark.parametrize(
    "pods",
    [[], [failed_pod("cleaned-up", "2026-10-02T12:00:00Z")]],
    ids=["no pod", "log gone"],
)
def test_a_failed_run_whose_pods_or_logs_are_gone_has_no_log(pods):
    assert run_with_failed_pods(pods, {}).failed_step_log("run-1") == ""


def test_a_run_kfp_cannot_read_raises_kfps_reason():
    # KFP answers 200 with an `error` in place of the run, e.g. for a relative MLflow run_url.
    unreadable = {"run_id": "r", "error": {"code": 2, "message": "invalid plugins_output"}}
    kubeflow = Kubeflow.__new__(Kubeflow)
    kubeflow.kubeflow = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=unreadable)),
        base_url="http://kubeflow.test",
    )

    with pytest.raises(RuntimeError, match="invalid plugins_output"):
        kubeflow.find_run("r")

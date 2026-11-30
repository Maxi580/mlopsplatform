import base64
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property

import httpx2 as httpx
from kubernetes import client
from kubernetes import config as kubernetes_config
from kubernetes.client.exceptions import ApiException

from mlp_api.endpoints.environment import EndpointEnvironment
from mlp_api.pipelines.compiler import StepEnvironment, endpoint_service_url
from mlp_core import config


@dataclass(frozen=True)
class KubeflowRun:
    state: str
    mlflow_run_url: str | None
    # Display name of each step that started -> its Kubeflow state.
    step_states: dict[str, str] = field(default_factory=dict)


class Cluster:
    """Kubeflow runs and the Kubernetes objects of their steps; tests swap in a fake."""

    def __init__(self):
        self.namespace = os.environ["KUBEFLOW_NAMESPACE"]
        self.steps = StepEnvironment.from_environment()
        self.endpoint_environment = EndpointEnvironment.from_environment()
        self.kubeflow = httpx.Client(base_url=f"{os.environ['KUBEFLOW_URL']}/apis/v2beta1")
        self.gpu_reporter_port = os.environ["GPU_REPORTER_PORT"]

    # Loaded on first use, so the API also starts outside a cluster.
    @cached_property
    def kubernetes_client(self) -> client.ApiClient:
        kubernetes_config.load_incluster_config()
        return client.ApiClient()

    @property
    def kubernetes(self) -> client.CoreV1Api:
        return client.CoreV1Api(self.kubernetes_client)

    def create_secret(self, name: str, values: dict[str, str]) -> None:
        secret = client.V1Secret(
            metadata=client.V1ObjectMeta(name=name, labels={config.PIPELINE_SECRET_LABEL: "true"}),
            string_data=values,
        )
        self.kubernetes.create_namespaced_secret(self.namespace, secret)

    def delete_secret(self, name: str) -> None:
        try:
            self.kubernetes.delete_namespaced_secret(name, self.namespace)
        except ApiException as error:
            if error.status != 404:
                raise

    def secret_ages(self) -> dict[str, timedelta]:
        secrets = self.kubernetes.list_namespaced_secret(
            self.namespace, label_selector=config.PIPELINE_SECRET_LABEL
        )
        now = datetime.now(UTC)
        return {s.metadata.name: now - s.metadata.creation_timestamp for s in secrets.items}

    def harness_secrets(self, name: str) -> dict[str, str]:
        """A Harness's secrets, from its Secret in the platform namespace; none without one."""
        secret_name = config.HARNESS_SECRET_NAME.format(name=name)
        try:
            secret = self.kubernetes.read_namespaced_secret(
                secret_name, self.endpoint_environment.namespace
            )
        except ApiException as error:
            if error.status != 404:
                raise
            return {}
        return {key: base64.b64decode(value).decode() for key, value in (secret.data or {}).items()}

    def set_harness_secrets(self, name: str, values: dict[str, str]) -> None:
        """Replaces a Harness's secrets; without any, it has no Secret."""
        secret_name = config.HARNESS_SECRET_NAME.format(name=name)
        namespace = self.endpoint_environment.namespace
        try:
            self.kubernetes.delete_namespaced_secret(secret_name, namespace)
        except ApiException as error:
            if error.status != 404:
                raise
        if values:
            metadata = client.V1ObjectMeta(name=secret_name)
            secret = client.V1Secret(metadata=metadata, string_data=values)
            self.kubernetes.create_namespaced_secret(namespace, secret)

    def submit_run(self, display_name: str, pipeline_spec: dict) -> str:
        run = {"display_name": display_name, "pipeline_spec": pipeline_spec}
        response = self.kubeflow.post("/runs", json=run)
        response.raise_for_status()
        return response.json()["run_id"]

    def find_run(self, run_id: str) -> KubeflowRun | None:
        """The run, or None once someone deleted it in the KFP UI."""
        response = self.kubeflow.get(f"/runs/{run_id}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        run = response.json()
        # KFP answers 200 with only an `error` for a run it can't read back.
        if "error" in run:
            raise RuntimeError(f"Kubeflow can't read run {run_id}: {run['error'].get('message')}")
        # KFP's MLflow plugin reports the run's MLflow Run here once it is configured.
        mlflow = run.get("plugins_output", {}).get("mlflow", {}).get("entries", {})
        steps = run.get("run_details", {}).get("task_details", [])
        names = step_display_names(run)
        return KubeflowRun(
            run["state"],
            mlflow.get("run_url", {}).get("value"),
            {
                names.get(s.get("display_name"), s.get("display_name")): s.get("state")
                for s in steps
            },
        )

    def terminate_run(self, run_id: str) -> None:
        response = self.kubeflow.post(f"/runs/{run_id}:terminate")
        if response.status_code != 404:
            response.raise_for_status()

    def delete_run(self, run_id: str) -> None:
        response = self.kubeflow.delete(f"/runs/{run_id}")
        if response.status_code != 404:
            response.raise_for_status()

    def is_waiting_for_gpu(self, run_id: str) -> bool:
        pods = self.kubernetes.list_namespaced_pod(
            self.namespace,
            label_selector=f"pipeline/runid={run_id}",
            field_selector="status.phase=Pending",
        )
        return any(is_held_back_for_gpu(pod) for pod in pods.items)

    def failed_step_log(self, run_id: str) -> str:
        """The log of the run's first failed step; empty once its pod or log is gone."""
        failed = self.kubernetes.list_namespaced_pod(
            self.namespace,
            label_selector=f"pipeline/runid={run_id}",
            field_selector="status.phase=Failed",
        ).items
        if not failed:
            return ""
        first = min(failed, key=lambda pod: pod.metadata.creation_timestamp)
        return self.container_log(first.metadata.name, config.STEP_CONTAINER, self.namespace)

    def container_log(
        self, pod: str, container: str, namespace: str, previous: bool = False
    ) -> str:
        """The attempt's log; empty once its pod is cleaned up or if that attempt never ran."""
        try:
            response = self.kubernetes.read_namespaced_pod_log(
                pod, namespace, container=container, previous=previous, _preload_content=False
            )
        except ApiException as error:
            if error.status in (400, 404):
                return ""
            raise
        # Read raw, as a log may hold anything, and the client decodes strictly and parses JSON.
        return response.data.decode("utf-8", "replace")

    def create_endpoint(self, manifests: dict[str, dict]) -> None:
        namespace = self.endpoint_environment.namespace
        client.AppsV1Api(self.kubernetes_client).create_namespaced_deployment(
            namespace, manifests["deployment"]
        )
        self.kubernetes.create_namespaced_service(namespace, manifests["service"])
        # The Judge has none.
        if "route" in manifests:
            client.CustomObjectsApi(self.kubernetes_client).create_namespaced_custom_object(
                **config.INGRESS_ROUTE_RESOURCE, namespace=namespace, body=manifests["route"]
            )

    def delete_endpoint(self, name: str) -> None:
        """Deletes whichever of the Endpoint's Deployment, Service and route exist."""
        namespace = self.endpoint_environment.namespace
        object_name = config.ENDPOINT_OBJECT_NAME.format(name=name)
        custom_objects = client.CustomObjectsApi(self.kubernetes_client)
        deletes = (
            lambda: client.AppsV1Api(self.kubernetes_client).delete_namespaced_deployment(
                object_name, namespace
            ),
            lambda: self.kubernetes.delete_namespaced_service(object_name, namespace),
            lambda: custom_objects.delete_namespaced_custom_object(
                **config.INGRESS_ROUTE_RESOURCE, namespace=namespace, name=object_name
            ),
        )
        for delete in deletes:
            try:
                delete()
            except ApiException as error:
                if error.status != 404:
                    raise

    def endpoint_state(self, name: str) -> str | None:
        """Its status from its pods, or ENDPOINT_CRASHING, never stored; None if deleted."""
        namespace = self.endpoint_environment.namespace
        try:
            deployment = client.AppsV1Api(self.kubernetes_client).read_namespaced_deployment(
                config.ENDPOINT_OBJECT_NAME.format(name=name), namespace
            )
        except ApiException as error:
            if error.status == 404:
                return None
            raise
        # A restart's old pods are cleaned up only a moment after their Deployment is deleted.
        pods = [
            pod
            for pod in self.endpoint_pods(name)
            if pod.metadata.creation_timestamp >= deployment.metadata.creation_timestamp
        ]
        if any(is_ready(pod) for pod in pods):
            return "running"
        # Not on the first restart, as a machine reboot restarts containers too.
        if any(is_crash_looping(pod) for pod in pods):
            return config.ENDPOINT_CRASHING
        if any(is_held_back_for_gpu(pod) for pod in pods):
            return config.WAITING_FOR_GPU
        return "pending"

    def endpoint_pods(self, name: str) -> list:
        return self.kubernetes.list_namespaced_pod(
            self.endpoint_environment.namespace,
            label_selector=f"{config.ENDPOINT_LABEL}={name}",
        ).items

    def endpoint_logs(self, name: str) -> str:
        """All Kubernetes still has of the Endpoint's containers, each's oldest attempt first."""
        namespace = self.endpoint_environment.namespace
        sections = []
        for pod in self.endpoint_pods(name):
            for container in container_statuses(pod):
                attempts = [
                    self.container_log(pod.metadata.name, container.name, namespace, previous)
                    for previous in (True, False)
                ]
                # While a container backs off, Kubernetes answers both with its last attempt.
                for log in filter(None, dict.fromkeys(attempts)):
                    sections.append(f"--- {pod.metadata.name}/{container.name} ---\n{log}")
        return "\n".join(sections)

    def endpoint_metrics(self, name: str) -> str:
        """vLLM's Prometheus metrics of the Endpoint, read through its Service."""
        timeout = config.ENDPOINT_METRICS_TIMEOUT.total_seconds()
        url = f"{endpoint_service_url(name, self.endpoint_environment.namespace)}/metrics"
        response = httpx.get(url, timeout=timeout)
        response.raise_for_status()
        return response.text

    def ask_endpoint(self, name: str, request: dict, timeout: float) -> dict:
        """The Endpoint's answer to a chat completion request, sent to its Service directly."""
        url = endpoint_service_url(name, self.endpoint_environment.namespace)
        response = httpx.post(
            f"{url}/v1/chat/completions", json={"model": name, **request}, timeout=timeout
        )
        response.raise_for_status()
        return response.json()

    def send_chat_request(
        self, name: str, request: dict, experiment_id: str, harnesses: str | None = None
    ) -> str:
        """The trace ID of a chat request the Endpoint answered through the Endpoint Proxy."""
        # Routed as the Endpoint Key check would route it, with what runs around the model.
        environment = self.endpoint_environment
        headers = {
            config.PROXY_UPSTREAM_HEADER: endpoint_service_url(name, environment.namespace),
            config.PROXY_EXPERIMENT_HEADER: experiment_id,
        }
        if harnesses:
            headers[config.PROXY_HARNESSES_HEADER] = harnesses
        response = httpx.post(
            f"{environment.proxy_url}/v1/chat/completions",
            json={"model": name, **request},
            headers=headers,
            timeout=config.SMOKE_TEST_CHAT_TIMEOUT.total_seconds(),
        )
        response.raise_for_status()
        return response.headers[config.TRACE_ID_HEADER]

    def send_routed_chat_request(self, request: dict) -> tuple[str, str]:
        """The trace ID of a chat request the Router answered, and the Endpoint it chose."""
        # Routed as the Router Key check would route it.
        response = httpx.post(
            f"{self.endpoint_environment.proxy_url}/v1/chat/completions",
            json={"model": config.AUTO_MODEL, **request},
            headers={config.PROXY_UPSTREAM_HEADER: config.PROXY_ROUTED},
            timeout=config.SMOKE_TEST_CHAT_TIMEOUT.total_seconds(),
        )
        response.raise_for_status()
        return response.headers[config.TRACE_ID_HEADER], response.json()["model"]

    def machine_gpu_readings(self) -> dict[str, list[dict]]:
        """Machine -> its reporter's GPU readings; a machine that doesn't answer is left out."""
        reporters = self.kubernetes.list_namespaced_pod(
            self.endpoint_environment.namespace,
            label_selector=config.GPU_REPORTER_SELECTOR,
            field_selector="status.phase=Running",
        )
        readings = {}
        for pod in reporters.items:
            try:
                response = httpx.get(
                    f"http://{pod.status.pod_ip}:{self.gpu_reporter_port}",
                    timeout=config.GPU_REPORTER_TIMEOUT.total_seconds(),
                )
                response.raise_for_status()
            except httpx.HTTPError:
                continue
            readings[pod.spec.node_name] = response.json()
        return readings

    def machine_gpu_slices(self) -> dict[str, int]:
        """Machine -> the `nvidia.com/gpu` its pods hold, in the namespaces that run GPU work."""
        slices = Counter()
        for namespace in (self.namespace, self.endpoint_environment.namespace):
            # A scheduled pod holds its slices from before it runs, while it downloads its model.
            pods = self.kubernetes.list_namespaced_pod(
                namespace, field_selector="status.phase!=Succeeded,status.phase!=Failed"
            )
            for pod in pods.items:
                if pod.spec.node_name:
                    slices[pod.spec.node_name] += sum(
                        int((container.resources.limits or {}).get(config.GPU_RESOURCE, 0))
                        for container in pod.spec.containers
                    )
        return dict(slices)


def is_held_back_for_gpu(pod) -> bool:
    # Kueue holds a GPU pod back until its GPU Share fits; the scheduler may still find none.
    return any(
        condition.reason == "SchedulingGated"
        or (
            condition.reason == "Unschedulable" and config.GPU_RESOURCE in (condition.message or "")
        )
        for condition in pod.status.conditions or []
    )


def is_ready(pod) -> bool:
    return any(c.type == "Ready" and c.status == "True" for c in pod.status.conditions or [])


def is_crash_looping(pod) -> bool:
    return any(
        container.state
        and container.state.waiting
        and container.state.waiting.reason == "CrashLoopBackOff"
        for container in container_statuses(pod)
    )


def container_statuses(pod) -> list:
    """The statuses of its init containers, which run first, then its containers."""
    return (pod.status.init_container_statuses or []) + (pod.status.container_statuses or [])


# KFP names a run's steps by task, e.g. `finetune-2`; the compiler's display names are in its spec.
def step_display_names(run: dict) -> dict[str, str]:
    """Each top-level task of the run -> the display name the compiler gave it."""
    spec = run.get("pipeline_spec", {}).get("pipeline_spec", {})
    tasks = spec.get("root", {}).get("dag", {}).get("tasks", {})
    return {task: found["taskInfo"]["name"] for task, found in tasks.items()}

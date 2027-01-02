import os
from collections import Counter
from functools import cached_property

import httpx2 as httpx
from kubernetes import client
from kubernetes import config as kubernetes_config
from kubernetes.client.exceptions import ApiException

from mlp_core import config


class Cluster:
    """Kubernetes and its machines' GPUs, which Kubeflow and ModelServers build on; tests swap in
    a fake."""

    def __init__(self):
        self.kubeflow_namespace = os.environ["KUBEFLOW_NAMESPACE"]
        self.platform_namespace = os.environ["PLATFORM_NAMESPACE"]
        self.gpu_reporter_port = os.environ["GPU_REPORTER_PORT"]

    # Loaded on first use, so the API also starts outside a cluster.
    @cached_property
    def kubernetes_client(self) -> client.ApiClient:
        kubernetes_config.load_incluster_config()
        return client.ApiClient()

    @property
    def kubernetes(self) -> client.CoreV1Api:
        return client.CoreV1Api(self.kubernetes_client)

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

    def machine_gpu_readings(self) -> dict[str, list[dict]]:
        """Machine -> its reporter's GPU readings; a machine that doesn't answer is left out."""
        reporters = self.kubernetes.list_namespaced_pod(
            self.platform_namespace,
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
        for namespace in (self.kubeflow_namespace, self.platform_namespace):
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


def failure_reason(log: str, retry: str) -> str:
    """The plain message for a GPU memory error, saying to `retry`, else the log's last lines."""
    lines = log.strip().splitlines()
    searched = "\n".join(lines[-config.FAILURE_SEARCHED_LINES :])
    for error, message in config.GPU_MEMORY_FAILURES:
        if error.search(searched):
            return message.format(retry=retry)
    if not lines:
        return config.NO_LOG_FAILURE
    # A progress bar can make one line huge, and this is sent with every listing.
    return "\n".join(lines[-config.FAILURE_SHOWN_LINES :])[-config.FAILURE_SHOWN_CHARACTERS :]

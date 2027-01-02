from collections.abc import Callable

import httpx2 as httpx
from kubernetes import client
from kubernetes.client.exceptions import ApiException

from mlp_api.gpu.cluster import Cluster, is_waiting_for_gpu
from mlp_api.serving.endpoints.environment import EndpointEnvironment, endpoint_service_url
from mlp_core import config


class ModelServers(Cluster):
    """The vLLM behind each Endpoint and its Kubernetes objects; tests swap in a fake."""

    def __init__(self):
        super().__init__()
        self.environment = EndpointEnvironment.from_environment()

    @property
    def deployments(self) -> client.AppsV1Api:
        return client.AppsV1Api(self.kubernetes_client)

    def create_endpoint(self, manifests: dict[str, dict]) -> None:
        """Creates the Endpoint's Service and route, unless they exist; they stay while it is
        paused."""
        namespace = self.environment.namespace
        create_if_missing(
            lambda: self.kubernetes.create_namespaced_service(namespace, manifests["service"])
        )
        # The Judge has none.
        if "route" in manifests:
            custom_objects = client.CustomObjectsApi(self.kubernetes_client)
            create_if_missing(
                lambda: custom_objects.create_namespaced_custom_object(
                    **config.INGRESS_ROUTE_RESOURCE, namespace=namespace, body=manifests["route"]
                )
            )

    def start_model_server(self, deployment: dict) -> None:
        """Creates the Deployment, unless it exists."""
        create_if_missing(
            lambda: self.deployments.create_namespaced_deployment(
                self.environment.namespace, deployment
            )
        )

    def stop_model_server(self, name: str) -> None:
        """Deletes the Endpoint's Deployment, if it has one; its pod goes a moment later."""
        object_name = config.ENDPOINT_OBJECT_NAME.format(name=name)
        delete_if_exists(
            lambda: self.deployments.delete_namespaced_deployment(
                object_name, self.environment.namespace
            )
        )

    def delete_endpoint(self, name: str) -> None:
        """Deletes whichever of the Endpoint's Deployment, Service and route exist."""
        namespace = self.environment.namespace
        object_name = config.ENDPOINT_OBJECT_NAME.format(name=name)
        custom_objects = client.CustomObjectsApi(self.kubernetes_client)
        self.stop_model_server(name)
        delete_if_exists(lambda: self.kubernetes.delete_namespaced_service(object_name, namespace))
        delete_if_exists(
            lambda: custom_objects.delete_namespaced_custom_object(
                **config.INGRESS_ROUTE_RESOURCE, namespace=namespace, name=object_name
            )
        )

    def endpoint_state(self, name: str) -> str | None:
        """Its status from its pods, or ENDPOINT_CRASHING, never stored; None if deleted."""
        namespace = self.environment.namespace
        try:
            deployment = self.deployments.read_namespaced_deployment(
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
        if any(is_waiting_for_gpu(pod) for pod in pods):
            return config.WAITING_FOR_GPU
        return "pending"

    def endpoint_pods(self, name: str) -> list:
        return self.kubernetes.list_namespaced_pod(
            self.environment.namespace,
            label_selector=f"{config.ENDPOINT_LABEL}={name}",
        ).items

    def endpoint_logs(self, name: str) -> str:
        """All Kubernetes still has of the Endpoint's containers, each's oldest attempt first."""
        namespace = self.environment.namespace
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
        url = f"{endpoint_service_url(name, self.environment.namespace)}/metrics"
        response = httpx.get(url, timeout=timeout)
        response.raise_for_status()
        return response.text

    def ask_endpoint(self, name: str, request: dict, timeout: float) -> dict:
        """The Endpoint's answer to a chat completion request, sent to its Service directly."""
        url = endpoint_service_url(name, self.environment.namespace)
        response = httpx.post(
            f"{url}/v1/chat/completions", json={"model": name, **request}, timeout=timeout
        )
        response.raise_for_status()
        return response.json()


def create_if_missing(create: Callable[[], object]) -> None:
    try:
        create()
    except ApiException as error:
        if error.status != 409:
            raise


def delete_if_exists(delete: Callable[[], object]) -> None:
    try:
        delete()
    except ApiException as error:
        if error.status != 404:
            raise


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

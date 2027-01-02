import os
from dataclasses import dataclass

from mlp_core import config


@dataclass(frozen=True)
class EndpointEnvironment:
    """Where Endpoints run and what with, from the API's environment; tests make their own."""

    namespace: str
    domain: str
    gpu_image: str
    object_store_url: str
    object_store_bucket: str
    mlflow_url: str
    # The Kueue LocalQueue an Endpoint waits in for its GPUs.
    gpu_queue: str

    @classmethod
    def from_environment(cls) -> "EndpointEnvironment":
        return cls(
            namespace=os.environ["PLATFORM_NAMESPACE"],
            domain=os.environ["DOMAIN"],
            gpu_image=os.environ["GPU_IMAGE"],
            object_store_url=os.environ["S3_ENDPOINT_URL"],
            object_store_bucket=os.environ["S3_BUCKET"],
            mlflow_url=os.environ["MLFLOW_URL"],
            gpu_queue=os.environ["GPU_QUEUE"],
        )


def endpoint_service_url(name: str, namespace: str) -> str:
    """Where the API and the Endpoint Proxy reach the Endpoint's vLLM inside the cluster."""
    object_name = config.ENDPOINT_OBJECT_NAME.format(name=name)
    return config.ENDPOINT_SERVICE_URL.format(
        object_name=object_name, namespace=namespace, port=config.VLLM_PORT
    )

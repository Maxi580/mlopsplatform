import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx2 as httpx
from kubernetes import client
from kubernetes.client.exceptions import ApiException

from mlp_api.finetuning.pipelines.compiler import StepEnvironment
from mlp_api.gpu.cluster import Cluster
from mlp_core import config


@dataclass(frozen=True)
class KubeflowRun:
    state: str
    mlflow_run_url: str | None


class Kubeflow(Cluster):
    """Kubeflow runs, their steps' pods and their Secrets; tests swap in a fake."""

    def __init__(self):
        super().__init__()
        self.steps = StepEnvironment.from_environment()
        self.kubeflow = httpx.Client(
            base_url=f"{os.environ['KUBEFLOW_URL']}/apis/v2beta1",
            timeout=config.KUBEFLOW_TIMEOUT.total_seconds(),
        )

    def create_secret(self, name: str, values: dict[str, str]) -> None:
        secret = client.V1Secret(
            metadata=client.V1ObjectMeta(name=name, labels={config.PIPELINE_SECRET_LABEL: "true"}),
            string_data=values,
        )
        self.kubernetes.create_namespaced_secret(self.kubeflow_namespace, secret)

    def delete_secret(self, name: str) -> None:
        try:
            self.kubernetes.delete_namespaced_secret(name, self.kubeflow_namespace)
        except ApiException as error:
            if error.status != 404:
                raise

    def secret_ages(self) -> dict[str, timedelta]:
        secrets = self.kubernetes.list_namespaced_secret(
            self.kubeflow_namespace, label_selector=config.PIPELINE_SECRET_LABEL
        )
        now = datetime.now(UTC)
        return {s.metadata.name: now - s.metadata.creation_timestamp for s in secrets.items}

    def submit_run(self, display_name: str, pipeline_spec: dict) -> str:
        run = {"display_name": display_name, "pipeline_spec": pipeline_spec}
        response = self.kubeflow.post("/runs", json=run)
        response.raise_for_status()
        return response.json()["run_id"]

    def find_run_id(self, display_name: str) -> str | None:
        """The ID of the run submitted under the name, or None."""
        named = {"operation": "EQUALS", "key": "display_name", "string_value": display_name}
        response = self.kubeflow.get(
            "/runs", params={"filter": json.dumps({"predicates": [named]})}
        )
        response.raise_for_status()
        runs = response.json().get("runs", [])
        return runs[0]["run_id"] if runs else None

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
        return KubeflowRun(run["state"], mlflow.get("run_url", {}).get("value"))

    def terminate_run(self, run_id: str) -> None:
        response = self.kubeflow.post(f"/runs/{run_id}:terminate")
        if response.status_code != 404:
            response.raise_for_status()

    def delete_run(self, run_id: str) -> None:
        response = self.kubeflow.delete(f"/runs/{run_id}")
        if response.status_code != 404:
            response.raise_for_status()

    def failed_step_log(self, run_id: str) -> str:
        """The log of the run's first failed step; empty once its pod or log is gone."""
        failed = self.kubernetes.list_namespaced_pod(
            self.kubeflow_namespace,
            label_selector=f"pipeline/runid={run_id}",
            field_selector="status.phase=Failed",
        ).items
        if not failed:
            return ""
        first = min(failed, key=lambda pod: pod.metadata.creation_timestamp)
        return self.container_log(
            first.metadata.name, config.STEP_CONTAINER, self.kubeflow_namespace
        )

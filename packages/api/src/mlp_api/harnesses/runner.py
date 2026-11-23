import os

import httpx2 as httpx

from mlp_core import config


class HarnessCodeError(Exception):
    """The Runner refused the Harness's code, with the Python error."""


class Runner:
    """The Runner's routes that load and stop Harnesses; tests swap in a fake."""

    def __init__(self):
        url = f"{os.environ['RUNNER_URL']}{config.RUNNER_HARNESSES_PATH}"
        self.client = httpx.Client(base_url=url, timeout=config.RUNNER_LOAD_TIMEOUT.total_seconds())

    def loaded(self) -> dict[str, str]:
        """Each loaded Harness's version."""
        return self.send("GET", "").json()

    def load(self, name: str, code: str, secrets: dict[str, str], version: str) -> list[dict]:
        """The Harness's functions once loaded; HarnessCodeError if its code doesn't load."""
        body = {"code": code, "secrets": secrets, "version": version}
        return self.send("PUT", f"/{name}", json=body).json()["functions"]

    def stop(self, name: str) -> None:
        self.send("DELETE", f"/{name}")

    def send(self, method: str, path: str, **options) -> httpx.Response:
        """The Runner's answer; RuntimeError if it has none, HarnessCodeError if it refused."""
        try:
            response = self.client.request(method, path, **options)
        except httpx.HTTPError as error:
            raise RuntimeError(f"The Runner did not answer: {error}") from None
        if response.status_code == 422:
            raise HarnessCodeError(response.json()["detail"])
        if response.is_error:
            raise RuntimeError(f"The Runner answered {response.status_code}: {response.text}")
        return response

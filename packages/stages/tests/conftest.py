import io
import json
from datetime import UTC, datetime
from pathlib import Path

import boto3
import httpx2 as httpx
import pytest

from mlp_stages import sandbox


class FakeSandbox:
    """Answers each snippet with the status set for its code, else `error`; runs nothing."""

    def __init__(self):
        self.batches = []
        self.statuses = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        snippets = json.loads(request.content)
        self.batches.append([snippet["code"] for snippet in snippets])
        results = [
            {"status": self.statuses.get(snippet["code"], "error"), "stdout": "4\n", "stderr": ""}
            for snippet in snippets
        ]
        return httpx.Response(200, json=results)


@pytest.fixture
def fake_sandbox(monkeypatch):
    fake = FakeSandbox()
    monkeypatch.setenv("SANDBOX_URL", "http://sandbox.test:8090")
    monkeypatch.setattr(
        sandbox, "sandbox_client", lambda: httpx.Client(transport=httpx.MockTransport(fake.handle))
    )
    return fake


class FakeS3:
    """Holds each bucket's objects by key and lists them a page at a time, as S3 does."""

    def __init__(self):
        self.buckets = {"platform": {}, "mlflow": {}, "mlpipeline": {}}
        # Key -> when it was uploaded, if not now, and the keys in the order they arrived.
        self.uploaded_at = {}
        self.uploads = []

    def list_buckets(self):
        return {"Buckets": [{"Name": name} for name in self.buckets]}

    def get_paginator(self, operation):
        return self

    def paginate(self, Bucket, Prefix):
        for key, content in list(self.buckets[Bucket].items()):
            if key.startswith(Prefix):
                uploaded_at = self.uploaded_at.get(key, datetime.now(UTC))
                yield {
                    "Contents": [{"Key": key, "Size": len(content), "LastModified": uploaded_at}]
                }

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.buckets[Bucket][Key])}

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(self.buckets[bucket][key])

    def upload_file(self, path, bucket, key):
        self.buckets[bucket][key] = Path(path).read_bytes()
        self.uploads.append(key)

    def delete_object(self, Bucket, Key):
        del self.buckets[Bucket][Key]

    def copy_object(self, Bucket, Key, CopySource, MetadataDirective):
        assert (CopySource, MetadataDirective) == ({"Bucket": Bucket, "Key": Key}, "REPLACE")
        self.uploaded_at[Key] = datetime.now(UTC)
        self.uploads.append(Key)


@pytest.fixture
def s3(monkeypatch):
    """The object store every step reaches, empty until a test writes into it."""
    fake = FakeS3()
    monkeypatch.setenv("S3_BUCKET", "platform")
    monkeypatch.setenv("MLFLOW_BUCKET", "mlflow")
    monkeypatch.setattr(boto3, "client", lambda service, config: fake)
    return fake

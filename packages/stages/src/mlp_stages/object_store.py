import os
from collections.abc import Iterator
from pathlib import Path

import boto3
from botocore.config import Config


def object_store():
    """The object store at AWS_ENDPOINT_URL, with the step's keys; tests swap in a fake."""
    s3_config = Config(signature_version="s3v4", s3={"addressing_style": "path"})
    return boto3.client("s3", config=s3_config)


def platform_location(key: str) -> str:
    """The key in the platform bucket as a location, which is `s3://<bucket>/<key or prefix>`."""
    return f"s3://{os.environ['S3_BUCKET']}/{key}"


def split_location(location: str) -> tuple[str, str]:
    bucket, key = location.removeprefix("s3://").split("/", 1)
    return bucket, key


def list_files(location: str) -> Iterator[dict]:
    """Every object whose key starts with the location's."""
    bucket, prefix = split_location(location)
    pages = object_store().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    for page in pages:
        yield from page.get("Contents", [])


def read_file(location: str) -> bytes:
    bucket, key = split_location(location)
    return object_store().get_object(Bucket=bucket, Key=key)["Body"].read()


def download_files(location: str, directory: Path, skipped_suffix: str | None = None) -> Path:
    """The directory, holding every file under the location but those with the suffix."""
    store, (bucket, prefix) = object_store(), split_location(location)
    for item in list_files(location):
        if skipped_suffix and item["Key"].endswith(skipped_suffix):
            continue
        path = directory / item["Key"].removeprefix(prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        store.download_file(bucket, item["Key"], str(path))
    return directory


def upload_files(directory: Path, location: str, last: str | None = None) -> None:
    """Uploads the directory's files, the one named `last` at the end."""
    store, (bucket, prefix) = object_store(), split_location(location)
    files = [path for path in directory.rglob("*") if path.is_file()]
    for path in sorted(files, key=lambda path: path.name == last):
        store.upload_file(str(path), bucket, prefix + path.relative_to(directory).as_posix())

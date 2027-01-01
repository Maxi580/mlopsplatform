import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from mlp_core import config
from mlp_core.model_files import fetched_files
from mlp_core.pipeline_request.references import cache_prefix, split_base_model_reference
from mlp_core.settings import size_in_bytes
from mlp_stages.evaluate.harness import archive_benchmark
from mlp_stages.object_store import (
    list_files,
    object_store,
    platform_location,
    split_location,
    upload_files,
)


def fetch(object_store_size: str, references: str) -> None:
    """Puts the pinned Base Models and the benchmarks' data into the Model Cache, unless there."""
    token = os.environ.get(config.SECRET_ENV_VARS["hf_token"]) or None

    # 1. What arrived whole stays; one that may expire during this Pipeline is renewed.
    missing = []
    for reference in references.split(","):
        fetched_at = find_fetched_at(reference)
        if fetched_at is None:
            missing.append(reference)
        elif datetime.now(UTC) - fetched_at > config.CACHE_ENTRY_RENEWAL_AGE:
            renew(reference)

    # 2. The rest fits into the object store.
    needed = sum(download_bytes(reference, token) for reference in missing)
    free = size_in_bytes(object_store_size) - used_bytes() if missing else 0
    if needed > free:
        raise RuntimeError(
            f"{', '.join(missing)} needs {needed} bytes but the object store has {free} of "
            f"{object_store_size} free; delete what you no longer need on the Storage page, or "
            "raise object_store_size"
        )

    # 3. Through the pod's disk into the bucket; `evaluate` logs a benchmark that failed as NA.
    for reference in missing:
        with tempfile.TemporaryDirectory() as directory:
            files = download(reference, Path(directory), token)
            if files is None:
                print(f"Downloading {reference} failed; see its harness's log above")
                continue
            (files / config.FETCHED_MARKER).touch()
            upload_files(files, cache_location(reference), last=config.FETCHED_MARKER)


def find_fetched_at(reference: str) -> datetime | None:
    """When the last file of the cached entry arrived; None if it isn't whole."""
    marker = next(list_files(cache_location(reference) + config.FETCHED_MARKER), None)
    return marker and marker["LastModified"]


def cache_location(reference: str) -> str:
    return platform_location(cache_prefix(reference))


# The store only dates a file copied onto itself anew, whatever its size.
def renew(reference: str) -> None:
    store, location = object_store(), cache_location(reference)
    bucket, _ = split_location(location)
    keys = [item["Key"] for item in list_files(location)]
    for key in sorted(keys, key=lambda key: key.endswith(f"/{config.FETCHED_MARKER}")):
        store.copy_object(
            Bucket=bucket,
            Key=key,
            CopySource={"Bucket": bucket, "Key": key},
            MetadataDirective="REPLACE",
        )


def download_bytes(reference: str, token: str | None) -> int:
    if not reference.startswith("hf:"):
        return config.BENCHMARKS[reference]["size_bytes"]
    return sum(file.size or 0 for file in base_model_files(reference, token))


def base_model_files(reference: str, token: str | None) -> list:
    repo, commit = split_base_model_reference(reference)
    info = HfApi(token=token or False).model_info(repo, revision=commit, files_metadata=True)
    return fetched_files(info.siblings or [])


def used_bytes() -> int:
    buckets = object_store().list_buckets()["Buckets"]
    return sum(item["Size"] for bucket in buckets for item in list_files(f"s3://{bucket['Name']}/"))


def download(reference: str, directory: Path, token: str | None) -> Path | None:
    """Where the Base Model's files or the benchmark's archive lie; None if its harness failed."""
    if not reference.startswith("hf:"):
        return archive_benchmark(reference, directory)
    repo, commit = split_base_model_reference(reference)
    files = [file.rfilename for file in base_model_files(reference, token)]
    return Path(
        snapshot_download(
            repo, revision=commit, token=token, cache_dir=directory, allow_patterns=files
        )
    )

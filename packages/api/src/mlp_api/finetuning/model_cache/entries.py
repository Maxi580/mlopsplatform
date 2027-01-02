from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Engine

from mlp_api.finetuning.in_use import refuse_while_in_use
from mlp_api.storage.object_store import ObjectStore
from mlp_core import config
from mlp_core.pipeline_request.references import cache_prefix, cached_reference


@dataclass(frozen=True)
class CacheEntry:
    """A Base Model at a commit or a benchmark's data in the Model Cache."""

    kind: str
    reference: str
    size_bytes: int
    # Its newest file's upload, which its expiry counts from.
    fetched_at: datetime
    # Whether fetch marked it; otherwise the next one downloads it again.
    complete: bool


def list_cache_entries(object_store: ObjectStore) -> list[CacheEntry]:
    """Every Base Model and benchmark in the Model Cache, by Reference."""
    prefixes = (config.BASE_MODELS_PREFIX, config.BENCHMARKS_PREFIX)
    return [entry for prefix in prefixes for entry in entries_under(object_store, prefix)]


def find_cache_entry(object_store: ObjectStore, reference: str) -> CacheEntry | None:
    return next(iter(entries_under(object_store, cache_prefix(reference))), None)


def free_cache_entry(engine: Engine, object_store: ObjectStore, reference: str) -> None:
    """Deletes the cached entry; LookupError if not cached, ValueError while in use."""
    if find_cache_entry(object_store, reference) is None:
        raise LookupError(f"{reference} is not in the Model Cache")
    refuse_while_in_use(engine, reference)
    object_store.delete_all(object_store.bucket, cache_prefix(reference))


def entries_under(object_store: ObjectStore, prefix: str) -> list[CacheEntry]:
    files = defaultdict(list)
    for item in object_store.list_objects(object_store.bucket, prefix):
        files[cached_reference(item["Key"])].append(item)
    return [
        CacheEntry(
            kind="base_model" if reference.startswith("hf:") else "benchmark",
            reference=reference,
            size_bytes=sum(item["Size"] for item in items),
            fetched_at=max(item["LastModified"] for item in items),
            complete=any(
                item["Key"] == cache_prefix(reference) + config.FETCHED_MARKER for item in items
            ),
        )
        for reference, items in sorted(files.items())
    ]

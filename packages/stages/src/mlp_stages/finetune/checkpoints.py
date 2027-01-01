import os
import time
from pathlib import Path

from transformers import TrainerCallback

from mlp_core import config
from mlp_stages.object_store import (
    download_files,
    list_files,
    object_store,
    platform_location,
    upload_files,
)


class CheckpointUploads(TrainerCallback):
    """Saves a Checkpoint every `minutes` and uploads it under `prefix`, keeping only the newest."""

    def __init__(self, prefix: str, minutes: int):
        self.prefix = prefix
        self.interval = minutes * 60
        self.last_saved = time.monotonic()

    # The trainer saves only when told to, as the platform sets `save_strategy: no`.
    def on_step_end(self, args, state, control, **kwargs):
        if time.monotonic() - self.last_saved >= self.interval:
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        upload_checkpoint(Path(args.output_dir) / f"checkpoint-{state.global_step}", self.prefix)
        self.last_saved = time.monotonic()


def upload_checkpoint(directory: Path, prefix: str) -> None:
    """Uploads the Checkpoint beside the one before it, then deletes that one."""
    uploaded = f"{prefix}{directory.name}/"
    # The completion marker goes last, so a Checkpoint holding it arrived whole.
    upload_files(directory, platform_location(uploaded), last=config.CHECKPOINT_COMPLETE_FILE)
    delete_files([key for key in checkpoint_keys(prefix) if not key.startswith(uploaded)])


def download_checkpoint(prefix: str, directory: Path) -> Path:
    """Where the newest whole Checkpoint under the prefix lies once downloaded."""
    whole = [
        key.removeprefix(prefix).split("/")[0]
        for key in checkpoint_keys(prefix)
        if key.endswith(f"/{config.CHECKPOINT_COMPLETE_FILE}")
    ]
    if not whole:
        raise SystemExit(
            f"No whole Checkpoint at {prefix} to resume from; it may have been deleted"
        )
    newest = max(whole, key=lambda name: int(name.removeprefix("checkpoint-")))
    return download_files(platform_location(f"{prefix}{newest}/"), directory / newest)


def delete_checkpoints(prefix: str) -> None:
    delete_files(checkpoint_keys(prefix))


def checkpoint_keys(prefix: str) -> list[str]:
    return [item["Key"] for item in list_files(platform_location(prefix))]


def delete_files(keys: list[str]) -> None:
    store, bucket = object_store(), os.environ["S3_BUCKET"]
    for key in keys:
        store.delete_object(Bucket=bucket, Key=key)

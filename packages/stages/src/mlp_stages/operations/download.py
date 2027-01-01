from pathlib import Path

from mlp_stages.object_store import download_files


def download(*files: str) -> None:
    """Downloads each `s3://<bucket>/<prefix>=<directory>` pair's objects into the directory."""
    for pair in files:
        location, directory = pair.split("=", 1)
        download_files(location, Path(directory))

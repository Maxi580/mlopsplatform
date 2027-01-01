from mlp_stages.operations.download import download

PREFIX = "1/run-abc/artifacts/model/"


def test_download_copies_every_file_of_the_model_version_into_its_directory(s3, tmp_path):
    s3.buckets["mlflow"] = {
        f"{PREFIX}config.json": b"{}",
        f"{PREFIX}nested/model.safetensors": b"weights",
        "1/run-other/artifacts/model/config.json": b"other",
    }

    download(f"s3://mlflow/{PREFIX}={tmp_path / 'weights'}")

    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["weights/config.json", "weights/nested/model.safetensors"]
    assert (tmp_path / "weights" / "nested" / "model.safetensors").read_bytes() == b"weights"

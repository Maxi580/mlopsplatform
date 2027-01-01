import json
import logging
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.utils import filter_repo_objects

from mlp_core import config
from mlp_stages.evaluate import harness
from mlp_stages.main import main
from mlp_stages.operations import fetch

HF_TOKEN = "hf_" + "s3cr3tT0ken" * 4
REPO = "Qwen/Qwen2.5-0.5B-Instruct"
COMMIT = "7ae557604adf67be50417f59c2c2f167def9a775"
BASE_MODEL = f"hf:{REPO}@{COMMIT}"
MODEL_PREFIX = f"models/hf/{REPO}/{COMMIT}/"
GSM8K_PREFIX = "benchmarks/lm_eval/gsm8k/"
# Repo -> its files on Hugging Face.
HUB_FILES = {
    REPO: {"config.json": b"{}", "model.safetensors": b"x" * 498, "consolidated.safetensors": b"y"}
}


class FakeHfApi:
    def __init__(self, token):
        pass

    def model_info(self, repo, revision, files_metadata):
        files = HUB_FILES[repo].items()
        return SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=name, size=len(data)) for name, data in files]
        )


class FakeHarnesses:
    """Records each process a harness runs in; a download writes its datasets where told to."""

    def __init__(self):
        self.runs = []
        self.failing = set()

    def __call__(self, command, env):
        if command[0] == config.BFCL_PYTHON:
            self.runs.append((command, env))
            return SimpleNamespace(returncode=0)
        if "mlp_stages.evaluate.evalscope_harness" in command:
            task_config = json.loads(command[-1])
            assert task_config["eval_type"] == "mock_llm"
            [task] = task_config["datasets"]
        else:
            assert command[command.index("--model") + 1] == "dummy"
            task = command[command.index("--tasks") + 1]
        self.runs.append((task, env))
        if task in self.failing:
            return SimpleNamespace(returncode=1)
        datasets = Path(env["HF_DATASETS_CACHE"])
        datasets.mkdir(parents=True)
        (datasets / "test.arrow").write_bytes(b"x" * 10)
        return SimpleNamespace(returncode=0)


@pytest.fixture
def harnesses(monkeypatch):
    fake = FakeHarnesses()
    monkeypatch.setattr(harness.subprocess, "run", fake)
    return fake


@pytest.fixture
def downloads(monkeypatch, tmp_path, s3):
    """Each Hugging Face download, which writes the repo's files where told to."""
    downloads = []

    def snapshot_download(repo, cache_dir, allow_patterns, **options):
        downloads.append((repo, options))
        for name in filter_repo_objects(HUB_FILES[repo], allow_patterns=allow_patterns):
            (Path(cache_dir) / name).write_bytes(HUB_FILES[repo][name])
        return str(cache_dir)

    monkeypatch.setattr(config, "BENCHMARKS_PATH", str(tmp_path / "benchmarks"))
    monkeypatch.setattr(fetch, "HfApi", FakeHfApi)
    monkeypatch.setattr(fetch, "snapshot_download", snapshot_download)
    # main() wraps stdout and stderr; monkeypatch puts the originals back.
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    return downloads


def mlp_stage(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["mlp-stage", *args])
    main()


def test_fetch_downloads_the_base_model_at_its_pinned_commit(monkeypatch, downloads):
    monkeypatch.setenv("HF_TOKEN", HF_TOKEN)

    mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)

    assert downloads == [
        (
            "Qwen/Qwen2.5-0.5B-Instruct",
            {"revision": "7ae557604adf67be50417f59c2c2f167def9a775", "token": HF_TOKEN},
        )
    ]


def test_fetch_downloads_anonymously_without_a_token(monkeypatch, downloads):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)

    assert downloads[0][1]["token"] is None


def test_secret_values_are_redacted_from_the_step_output(monkeypatch, downloads, capsys):
    monkeypatch.setenv("HF_TOKEN", HF_TOKEN)

    def leak(repo, **options):
        print(f"token={options['token']}")
        logging.getLogger("huggingface_hub").warning("header Bearer %s", options["token"])
        raise RuntimeError(f"401 for token {options['token']}")

    monkeypatch.setattr(fetch, "snapshot_download", leak)

    with pytest.raises(RuntimeError):
        mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)

    output = capsys.readouterr()
    assert HF_TOKEN not in output.out + output.err
    assert "token=***" in output.out
    assert "Bearer ***" in output.err


def test_cleanup_runs(monkeypatch, downloads):
    mlp_stage(monkeypatch, "cleanup")


def test_fetch_uploads_the_base_model_and_marks_it_once_it_arrived_whole(
    monkeypatch, downloads, s3
):
    mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)

    assert set(s3.buckets["platform"]) == {
        f"{MODEL_PREFIX}config.json",
        f"{MODEL_PREFIX}model.safetensors",
        f"{MODEL_PREFIX}fetched",
    }
    assert s3.uploads[-1] == f"{MODEL_PREFIX}fetched"


def test_a_fetched_base_model_is_not_downloaded_again_and_needs_no_room(monkeypatch, downloads, s3):
    mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)
    mlp_stage(monkeypatch, "fetch", "0", BASE_MODEL)

    assert len(downloads) == 1


def test_a_base_model_that_did_not_arrive_whole_is_downloaded_again(monkeypatch, downloads, s3):
    s3.buckets["platform"][f"{MODEL_PREFIX}config.json"] = b"{}"

    mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)

    assert len(downloads) == 1


@pytest.mark.parametrize(("age", "renewed"), [(19, False), (21, True)])
def test_an_entry_older_than_20_days_is_renewed_so_it_does_not_expire_in_use(
    monkeypatch, downloads, s3, age, renewed
):
    keys = [f"{MODEL_PREFIX}fetched", f"{MODEL_PREFIX}model.safetensors"]
    for key in keys:
        s3.buckets["platform"][key] = b""
        s3.uploaded_at[key] = datetime.now(UTC) - timedelta(days=age)

    mlp_stage(monkeypatch, "fetch", "100Gi", BASE_MODEL)

    # The marker last, as after a download.
    assert s3.uploads == (keys[::-1] if renewed else [])
    assert downloads == []


def test_fetch_fails_clearly_when_the_download_does_not_fit(monkeypatch, downloads, s3):
    s3.buckets["mlflow"]["1/run/artifacts/model/model.safetensors"] = b"x" * 600

    message = "needs 500 bytes but the object store has 400 of 1000 free"
    with pytest.raises(RuntimeError, match=message):
        mlp_stage(monkeypatch, "fetch", "1000", BASE_MODEL)

    assert downloads == []


def test_evaluate_unpacks_what_fetch_left_of_a_benchmark(
    monkeypatch, tmp_path, downloads, s3, harnesses
):
    mlp_stage(monkeypatch, "fetch", "100Gi", f"{BASE_MODEL},lm_eval:gsm8k")

    [(task, env)] = harnesses.runs
    assert task == "gsm8k"
    benchmark = tmp_path / "benchmarks" / "lm_eval" / "gsm8k"
    assert env["HF_DATASETS_CACHE"] == str(benchmark / "datasets")
    assert env["HF_HUB_CACHE"] == str(benchmark / "hub")
    assert s3.uploads[-2:] == [f"{GSM8K_PREFIX}data.tar", f"{GSM8K_PREFIX}fetched"]

    shutil.rmtree(benchmark)
    assert harness.unpack_benchmark("lm_eval:gsm8k", tmp_path / "scratch")
    assert (benchmark / "datasets" / "test.arrow").read_bytes() == b"x" * 10


def test_a_fetched_benchmark_is_not_downloaded_again(monkeypatch, downloads, harnesses):
    mlp_stage(monkeypatch, "fetch", "100Gi", "lm_eval:gsm8k")
    mlp_stage(monkeypatch, "fetch", "100Gi", "lm_eval:gsm8k")

    assert len(harnesses.runs) == 1
    assert downloads == []


def test_a_benchmark_that_fails_to_download_is_left_out_and_fetch_goes_on(
    monkeypatch, tmp_path, downloads, s3, harnesses
):
    harnesses.failing.add("gsm8k")

    mlp_stage(monkeypatch, "fetch", "100Gi", "lm_eval:gsm8k,lm_eval:ifeval")

    assert not any(key.startswith(GSM8K_PREFIX) for key in s3.buckets["platform"])
    assert "benchmarks/lm_eval/ifeval/fetched" in s3.buckets["platform"]
    assert not harness.unpack_benchmark("lm_eval:gsm8k", tmp_path / "scratch")


def test_benchmark_sizes_count_towards_the_room_fetch_needs(monkeypatch, downloads, harnesses):
    size = config.BENCHMARKS["lm_eval:gsm8k"]["size_bytes"]

    with pytest.raises(RuntimeError, match=f"needs {500 + size} bytes"):
        mlp_stage(monkeypatch, "fetch", str(size), f"{BASE_MODEL},lm_eval:gsm8k")

    assert (downloads, harnesses.runs) == ([], [])


def test_an_evalscope_benchmark_downloads_through_modelscope(
    monkeypatch, tmp_path, downloads, s3, harnesses
):
    mlp_stage(monkeypatch, "fetch", "100Gi", "evalscope:mbpp_plus")

    [(task, env)] = harnesses.runs
    assert task == "mbpp_plus"
    benchmark = tmp_path / "benchmarks" / "evalscope" / "mbpp_plus"
    assert env["MODELSCOPE_CACHE"] == str(benchmark / "modelscope")
    assert env["EVALSCOPE_CACHE"] == str(benchmark / "evalscope")
    assert "benchmarks/evalscope/mbpp_plus/fetched" in s3.buckets["platform"]


def test_a_bfcl_benchmark_only_needs_bfcl_installed_as_its_datasets_ship_with_it(
    monkeypatch, downloads, s3, harnesses
):
    mlp_stage(monkeypatch, "fetch", "100Gi", "bfcl:simple_python")

    [(command, _)] = harnesses.runs
    assert command == [config.BFCL_PYTHON, "-c", "import bfcl_eval"]
    assert "benchmarks/bfcl/simple_python/fetched" in s3.buckets["platform"]

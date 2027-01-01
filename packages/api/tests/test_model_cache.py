from datetime import UTC, datetime, timedelta

import pytest

from mlp_api.pipelines.hugging_face import HubModel
from mlp_core import api_paths, config
from mlp_core.pipeline_request.references import cache_prefix

from .test_datasets import CHAT, jsonl, upload
from .test_pipeline_request import BASE_MODEL, COMMIT, pipeline_request
from .test_pipelines import finish_run, reconcile, submit

USED_BASE_MODEL = f"hf:{BASE_MODEL}@{COMMIT}"
OLD = "hf:org/old@" + "1" * 40
NEW = "hf:org/new@" + "3" * 40
GSM8K = "lm_eval:gsm8k"
IFEVAL = "lm_eval:ifeval"


def cache_entry(object_store, reference, size_bytes, days_since_fetch=0, complete=True):
    """Leaves the Base Model or benchmark in the platform bucket as fetch does."""
    files = {"model.safetensors": b"x" * size_bytes}
    if complete:
        files[config.FETCHED_MARKER] = b""
    for name, content in files.items():
        key = cache_prefix(reference) + name
        object_store.objects[key] = content
        object_store.uploaded_at[key] = datetime.now(UTC) - timedelta(days=days_since_fetch)


def cached(api) -> dict[str, int]:
    response = api.get(api_paths.MODEL_CACHE)
    assert response.status_code == 200, response.text
    return {entry["reference"]: entry["size_bytes"] for entry in response.json()}


def free(api, reference):
    return api.delete(api_paths.MODEL_CACHE, params={"reference": reference})


@pytest.fixture
def running_pipeline(logged_in_api, hugging_face, cluster) -> int:
    """A running Pipeline training on USED_BASE_MODEL."""
    hugging_face.models[BASE_MODEL] = HubModel(commit=COMMIT, needs_remote_code=False)
    upload(logged_in_api, "chat", jsonl(CHAT))
    response = submit(logged_in_api)
    assert response.status_code == 202, response.text
    finish_run(cluster, "RUNNING")
    reconcile(logged_in_api)
    return response.json()["id"]


def test_cached_base_models_are_listed_with_their_size_and_download_date(
    logged_in_api, object_store
):
    cache_entry(object_store, OLD, 300, days_since_fetch=2)

    response = logged_in_api.get(api_paths.MODEL_CACHE)

    assert response.status_code == 200, response.text
    [entry] = response.json()
    assert (entry["kind"], entry["reference"], entry["size_bytes"]) == ("base_model", OLD, 300)
    fetched_at = datetime.fromisoformat(entry["fetched_at"])
    assert abs(datetime.now(UTC) - timedelta(days=2) - fetched_at) < timedelta(minutes=1)


def test_an_empty_model_cache_lists_nothing(logged_in_api, object_store):
    assert cached(logged_in_api) == {}


def test_freeing_an_unused_base_model_deletes_it(logged_in_api, object_store):
    cache_entry(object_store, OLD, 300)
    cache_entry(object_store, NEW, 100)

    assert free(logged_in_api, OLD).status_code == 204

    assert cached(logged_in_api) == {NEW: 100}


def test_freeing_a_base_model_a_running_pipeline_uses_is_refused_naming_it(
    logged_in_api, object_store, running_pipeline
):
    cache_entry(object_store, USED_BASE_MODEL, 300)

    response = free(logged_in_api, USED_BASE_MODEL)

    assert response.status_code == 409
    assert f"qwen-sft (#{running_pipeline})" in response.json()["detail"]
    assert cached(logged_in_api) == {USED_BASE_MODEL: 300}


def test_freeing_an_uncached_base_model_is_not_found(logged_in_api, object_store):
    assert free(logged_in_api, OLD).status_code == 404


def test_cached_benchmarks_are_listed_beside_base_models(logged_in_api, object_store):
    cache_entry(object_store, OLD, 300)
    cache_entry(object_store, GSM8K, 200)

    entries = logged_in_api.get(api_paths.MODEL_CACHE).json()

    assert [(e["kind"], e["reference"], e["size_bytes"]) for e in entries] == [
        ("base_model", OLD, 300),
        ("benchmark", GSM8K, 200),
    ]


def test_freeing_a_benchmark_deletes_its_datasets(logged_in_api, object_store):
    cache_entry(object_store, GSM8K, 200)
    cache_entry(object_store, IFEVAL, 100)

    assert free(logged_in_api, GSM8K).status_code == 204

    assert cached(logged_in_api) == {IFEVAL: 100}


def test_freeing_a_benchmark_a_running_pipeline_evaluates_is_refused(
    logged_in_api, object_store, hub_and_dataset, cluster
):
    request = {**pipeline_request(), "evaluate": {"benchmarks": [GSM8K]}}
    assert submit(logged_in_api, request).status_code == 202
    cache_entry(object_store, GSM8K, 200)

    assert free(logged_in_api, GSM8K).status_code == 409

    assert cached(logged_in_api) == {GSM8K: 200}


def test_the_model_cache_requires_login(api):
    assert api.get(api_paths.MODEL_CACHE).status_code == 401


def validate(api):
    return api.post(api_paths.VALIDATE_PIPELINE, json={"request": pipeline_request()})


@pytest.fixture
def hub_and_dataset(logged_in_api, hugging_face):
    hugging_face.models[BASE_MODEL] = HubModel(commit=COMMIT, needs_remote_code=False)
    upload(logged_in_api, "chat", jsonl(CHAT))


def test_validate_lists_an_uncached_base_model_as_still_to_download(
    logged_in_api, object_store, hugging_face, hub_and_dataset
):
    hugging_face.sizes[BASE_MODEL] = 400

    answer = validate(logged_in_api).json()

    assert answer["downloads"] == [
        {"kind": "base_model", "ref": USED_BASE_MODEL, "bytes": 400, "cached": False}
    ]
    assert (answer["download_bytes"], answer["cached_bytes"]) == (400, 0)


def test_a_cached_base_model_is_marked_cached_and_left_out_of_the_total(
    logged_in_api, object_store, hugging_face, hub_and_dataset
):
    cache_entry(object_store, USED_BASE_MODEL, 300)

    answer = validate(logged_in_api).json()

    assert answer["downloads"] == [
        {"kind": "base_model", "ref": USED_BASE_MODEL, "bytes": 300, "cached": True}
    ]
    assert (answer["download_bytes"], answer["cached_bytes"]) == (0, 300)


def test_a_base_model_that_did_not_arrive_whole_is_still_to_download(
    logged_in_api, object_store, hugging_face, hub_and_dataset
):
    cache_entry(object_store, USED_BASE_MODEL, 300, complete=False)
    hugging_face.sizes[BASE_MODEL] = 400

    assert validate(logged_in_api).json()["download_bytes"] == 400


def test_submit_answers_with_the_downloads_too(
    logged_in_api, object_store, hugging_face, hub_and_dataset
):
    hugging_face.sizes[BASE_MODEL] = 400

    answer = submit(logged_in_api).json()

    assert [download["ref"] for download in answer["downloads"]] == [USED_BASE_MODEL]
    assert answer["download_bytes"] == 400

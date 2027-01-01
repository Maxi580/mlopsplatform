import json
import struct

import pytest

from mlp_core import api_paths, config

from .test_endpoints import (
    PINNED_QWEN,
    QWEN,
    endpoints,
    qwen_on_the_hub,  # noqa: F401
    reconcile,
    register,
    register_adapter,
    start,
    stop,
)

NOTES = [{"label": "Strengths", "text": "SQL over our warehouse"}]


def set_profile(api, name="chat", **profile):
    return api.put(api_paths.ENDPOINT_PROFILE.format(name=name), json=profile)


def safetensors(**shapes) -> bytes:
    """A safetensors file with tensors of the shapes, and no data, which only its header needs."""
    header = {"__metadata__": {"format": "pt"}}
    header |= {
        name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in shapes.items()
    }
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded


def test_an_endpoint_starts_with_its_tags_and_notes(logged_in_api, qwen_on_the_hub, cluster):  # noqa: F811
    response = start(logged_in_api, tags=["sql"], notes=NOTES)

    assert response.status_code == 201, response.text
    assert response.json()["profile"] == {"tags": ["sql"], "notes": NOTES}
    assert "tags" not in response.json()["spec"]


def test_a_profile_changes_while_it_runs_or_is_stopped(logged_in_api, qwen_on_the_hub, cluster):  # noqa: F811
    start(logged_in_api)

    running = set_profile(logged_in_api, tags=["german", "support"], notes=NOTES)
    stop(logged_in_api)
    stopped = set_profile(logged_in_api, tags=["german"])

    assert running.status_code == stopped.status_code == 200, running.text
    assert running.json()["profile"] == {"tags": ["german", "support"], "notes": NOTES}
    [listed] = endpoints(logged_in_api)
    assert listed["profile"] == {"tags": ["german"], "notes": []}


def test_an_endpoint_without_a_profile_has_empty_tags_and_notes(
    logged_in_api,
    qwen_on_the_hub,  # noqa: F811
    cluster,  # noqa: F811
):
    start(logged_in_api)

    assert endpoints(logged_in_api)[0]["profile"] == {"tags": [], "notes": []}


@pytest.mark.parametrize(
    "profile",
    [{"tags": [""]}, {"notes": [{"label": "", "text": "x"}]}, {"notes": [{"text": "x"}]}, {"x": 1}],
)
def test_an_invalid_profile_is_refused(logged_in_api, qwen_on_the_hub, cluster, profile):  # noqa: F811
    start(logged_in_api)

    assert set_profile(logged_in_api, **profile).status_code == 422


def test_the_profile_of_an_unknown_endpoint_is_not_found(logged_in_api):
    assert set_profile(logged_in_api, "nobody", tags=["x"]).status_code == 404


@pytest.mark.parametrize("name", config.PLATFORM_ENDPOINT_NAMES)
def test_the_platforms_own_endpoints_have_no_profile(logged_in_api, name):
    assert set_profile(logged_in_api, name, tags=["x"]).status_code == 409


def test_a_base_model_endpoint_derives_its_size_tool_calling_and_length(
    logged_in_api,
    qwen_on_the_hub,  # noqa: F811
    hugging_face,
    cluster,  # noqa: F811
):
    hugging_face.parameters[QWEN] = 596_049_920

    start(logged_in_api, max_model_len=8192)

    derived = endpoints(logged_in_api)[0]["derived"]
    assert derived == {"parameter_count": 596_049_920, "tools": True, "max_model_len": 8192}


def test_full_weights_count_the_parameters_in_their_safetensors_headers(
    logged_in_api, cluster, model_registry, object_store
):
    files = {
        "config.json": b"{}",
        "model-00001-of-00002.safetensors": safetensors(embed=[100, 8], norm=[8]),
        "model-00002-of-00002.safetensors": safetensors(head=[8, 100]),
    }
    register(
        model_registry, object_store, "uploaded", {"weights": "full", "tool_parser": "none"}, files
    )

    start(logged_in_api, "model:uploaded")

    derived = endpoints(logged_in_api)[0]["derived"]
    assert derived["parameter_count"] == 100 * 8 + 8 + 8 * 100
    assert derived["tools"] is False


def test_an_adapter_counts_as_its_base_and_a_quantized_model_as_its_parent(
    logged_in_api,
    qwen_on_the_hub,  # noqa: F811
    hugging_face,
    cluster,
    model_registry,
    object_store,  # noqa: F811
):
    hugging_face.parameters[QWEN] = 596_049_920
    register_adapter(model_registry, object_store, "lora", PINNED_QWEN)
    register(
        model_registry,
        object_store,
        "small",
        {"weights": "full", "quantization": "w4a16", "parent": PINNED_QWEN},
        {"config.json": b"{}", "model.safetensors": safetensors(packed=[10, 10])},
    )

    start(logged_in_api, "model:lora", name="lora")
    start(logged_in_api, "model:small", name="small")

    counts = {e["name"]: e["derived"]["parameter_count"] for e in endpoints(logged_in_api)}
    assert counts == {"lora": 596_049_920, "small": 596_049_920}


def test_a_size_that_cant_be_read_is_unknown_and_the_endpoint_still_starts(
    logged_in_api,
    qwen_on_the_hub,  # noqa: F811
    cluster,  # noqa: F811
):
    response = start(logged_in_api)

    assert response.status_code == 201, response.text
    reconcile(logged_in_api)
    assert endpoints(logged_in_api)[0]["derived"]["parameter_count"] is None

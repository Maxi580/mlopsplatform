from types import SimpleNamespace

import pytest

from mlp_core.model_files import can_stream, fetched_files


@pytest.mark.parametrize(
    ("paths", "quant_method", "streamable"),
    [
        (["m/config.json", "m/model.safetensors"], None, True),
        (["m/model.safetensors"], "compressed-tensors", True),
        # vLLM loads 4-bit weights with a loader of their own.
        (["m/model.safetensors"], "bitsandbytes", False),
        (["m/pytorch_model.bin"], None, False),
        (["m/model.safetensors", "m/consolidated.safetensors"], None, False),
    ],
)
def test_vllm_streams_one_copy_of_safetensors_weights(paths, quant_method, streamable):
    model_config = {"quantization_config": {"quant_method": quant_method}} if quant_method else {}

    assert can_stream(paths, model_config) is streamable


@pytest.mark.parametrize(
    ("paths", "fetched"),
    [
        (
            ["config.json", "model.safetensors", "consolidated.safetensors", "original/a.pth"],
            ["config.json", "model.safetensors"],
        ),
        (["params.json", "consolidated.safetensors"], ["params.json", "consolidated.safetensors"]),
    ],
)
def test_fetch_leaves_out_consolidated_weights_only_beside_others(paths, fetched):
    files = fetched_files([SimpleNamespace(rfilename=path) for path in paths])

    assert [file.rfilename for file in files] == fetched

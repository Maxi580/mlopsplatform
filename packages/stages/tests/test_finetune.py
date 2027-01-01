import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from mlp_core import config


# Unsloth must be imported before these, so only the backend chosen by the request imports them.
@pytest.mark.parametrize("step", ["mlp_stages.finetune.main", "mlp_stages.sweep.main"])
def test_a_training_step_imports_no_training_library_before_its_backend(step):
    pytest.importorskip("torch", reason="needs a trainer extra, e.g. uv sync --extra gpu")
    libraries = ["transformers", "trl", "peft", "unsloth"]
    check = f"import sys, {step}; print([m for m in {libraries} if m in sys.modules])"

    imported = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)

    assert imported.stdout.strip() == "[]", imported.stderr


@pytest.fixture
def phase_process(monkeypatch, tmp_path):
    """Runs `mlp-stage finetune` with fakes around it."""
    pytest.importorskip("torch", reason="needs a trainer extra, e.g. uv sync --extra gpu")
    from mlp_stages.finetune import checkpoints
    from mlp_stages.finetune import main as finetune_main
    from mlp_stages.main import main

    fakes = SimpleNamespace(registered=[], deleted=[], output=tmp_path / "model_version")
    backend = ModuleType("mlp_stages.finetune.backends.hf")
    backend.load_tokenizer = lambda path: SimpleNamespace(chat_template="{{ messages }}")
    backend.build_trainer = lambda *arguments: FakeTrainer()
    backend.save_model_version = lambda trainer, phase, tokenizer, directory, base: None
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setattr(
        finetune_main, "model_with_adapter", lambda reference, scratch: (BASE_MODEL, tmp_path, None)
    )

    def download_dataset_version(reference, directory):
        path = directory / "rows.jsonl"
        path.write_text(json.dumps({"text": "Hello"}) + "\n")
        return path

    monkeypatch.setattr(finetune_main, "download_dataset_version", download_dataset_version)
    monkeypatch.setattr(finetune_main, "phase_tags", lambda *arguments: {})

    def register_model_version(directory, run_id, request, tags):
        fakes.registered.append(run_id)
        return "model:qwen-sft@1"

    monkeypatch.setattr(finetune_main, "register_model_version", register_model_version)
    monkeypatch.setattr(checkpoints, "delete_checkpoints", fakes.deleted.append)
    monkeypatch.setenv("MLFLOW_RUN_ID", "run-1")
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)

    def run():
        arguments = ["7", "0", json.dumps(REQUEST), "", "", "", "30", ""]
        monkeypatch.setattr(sys, "argv", ["mlp-stage", "finetune", *arguments, str(fakes.output)])
        main()

    fakes.run = run
    return fakes


class FakeTrainer:
    def __init__(self):
        self.model = SimpleNamespace(config=SimpleNamespace(model_type="qwen2"))

    def add_callback(self, callback):
        pass

    def train(self, resume_from_checkpoint):
        pass


BASE_MODEL = "hf:Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775"
REQUEST = {
    "name": "qwen-sft",
    "finetune": {
        "base_model": BASE_MODEL,
        "backend": "hf",
        "phases": [
            {
                "algorithm": "sft",
                "dataset": "dataset:chat@1",
                "settings": {
                    "learning_rate": 1e-4,
                    "num_train_epochs": 1,
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "max_length": 64,
                },
            }
        ],
    },
}


def test_a_phase_registers_its_model_version_and_writes_the_output(phase_process):
    phase_process.run()

    assert phase_process.registered == ["run-1"]
    assert phase_process.output.read_text() == "model:qwen-sft@1"
    assert phase_process.deleted == ["checkpoints/7/0/"]


def test_a_due_checkpoint_is_saved_and_uploaded(monkeypatch):
    pytest.importorskip("torch", reason="needs a trainer extra, e.g. uv sync --extra gpu")
    from mlp_stages.finetune import checkpoints

    uploaded = []
    monkeypatch.setattr(checkpoints, "upload_checkpoint", lambda *arguments: uploaded.append(1))
    callback = checkpoints.CheckpointUploads("checkpoints/7/0/", 0)
    args = SimpleNamespace(output_dir="out")
    state = SimpleNamespace(global_step=3)
    control = SimpleNamespace(should_save=False)

    callback.on_step_end(args, state, control)
    callback.on_save(args, state, control)

    assert control.should_save
    assert len(uploaded) == 1


def test_the_newest_whole_checkpoint_replaces_the_one_before_it_and_is_resumed(tmp_path, s3):
    pytest.importorskip("transformers", reason="needs a trainer extra, e.g. uv sync --extra gpu")
    from mlp_stages.finetune import checkpoints

    for step in (10, 20):
        directory = tmp_path / f"checkpoint-{step}"
        directory.mkdir()
        (directory / config.CHECKPOINT_COMPLETE_FILE).write_text("{}")
        (directory / "weights").write_text(f"step {step}")
        checkpoints.upload_checkpoint(directory, "checkpoints/7/0/")
    # One whose upload was cut off.
    s3.buckets["platform"]["checkpoints/7/0/checkpoint-30/weights"] = b"half"

    resumed = checkpoints.download_checkpoint("checkpoints/7/0/", tmp_path / "resume")

    assert resumed == tmp_path / "resume" / "checkpoint-20"
    assert (resumed / "weights").read_text() == "step 20"
    assert not checkpoints.checkpoint_keys("checkpoints/7/0/checkpoint-10/")

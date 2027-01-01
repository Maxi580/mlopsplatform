import importlib.util
from pathlib import Path

import pytest

lm_eval = pytest.importorskip("lm_eval", reason="needs the gpu extra: uv sync --extra gpu")

import evaluate  # noqa: E402

from mlp_stages.evaluate import lm_eval_harness  # noqa: E402

ADD = "def add(a, b):\n    return a + b"
ADD_TEST = "assert add(2, 3) == 5"


@pytest.fixture(autouse=True)
def restored_metrics(monkeypatch):
    # The shim patches it; monkeypatch puts the original back.
    monkeypatch.setattr(evaluate, "load", evaluate.load)


def lm_eval_task_utils(task: str):
    """The `utils.py` of an lm-eval task, imported as lm-eval does when it loads the task."""
    path = Path(lm_eval.__file__).parent / "tasks" / task / "utils.py"
    spec = importlib.util.spec_from_file_location(f"{task}_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_humaneval_runs_each_program_and_its_tests_in_the_sandbox(fake_sandbox):
    lm_eval_harness.score_code_in_sandbox()
    utils = lm_eval_task_utils("humaneval")
    fake_sandbox.statuses[f"{ADD}\n{ADD_TEST}"] = "ok"

    score = utils.pass_at_k(references=[ADD_TEST], predictions=[[ADD]], k=[1])

    assert score == {"pass@1": 1.0}
    assert fake_sandbox.batches[-1] == [f"{ADD}\n{ADD_TEST}"]


def test_mbpp_scores_a_program_that_fails_its_tests_as_zero(fake_sandbox):
    lm_eval_harness.score_code_in_sandbox()
    utils = lm_eval_task_utils("mbpp")

    assert utils.pass_at_1(references=ADD_TEST, predictions=["def add(a, b): pass"]) == 0.0
    assert fake_sandbox.batches[-1] == [f"def add(a, b): pass\n{ADD_TEST}"]


def test_pass_at_k_counts_the_candidates_that_passed_from_one_batch(fake_sandbox):
    lm_eval_harness.score_code_in_sandbox()
    fake_sandbox.statuses[f"{ADD}\n{ADD_TEST}"] = "ok"
    code_eval = evaluate.load("code_eval")

    score, _ = code_eval.compute(
        references=[ADD_TEST, ADD_TEST], predictions=[[ADD, "pass"], ["pass", "pass"]], k=[1, 2, 3]
    )

    assert score == {"pass@1": 0.25, "pass@2": 0.5}
    assert len(fake_sandbox.batches) == 1

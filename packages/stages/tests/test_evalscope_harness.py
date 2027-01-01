import pytest

pytest.importorskip("evalscope", reason="needs the evalscope extra: uv sync --extra evalscope")

from evalscope.api.dataset import Sample  # noqa: E402
from evalscope.api.evaluator import TaskState  # noqa: E402
from evalscope.api.mixin import CodeExecutionSandboxMixin  # noqa: E402
from evalscope.api.registry import get_benchmark  # noqa: E402
from evalscope.config import TaskConfig  # noqa: E402

from mlp_stages.evaluate import evalscope_harness  # noqa: E402

ADD = "def add(a, b):\n    return a + b"
ADD_TEST = "assert add(2, 3) == 5"


@pytest.fixture(autouse=True)
def restored_mixin(monkeypatch):
    # The shim patches these; monkeypatch puts the originals back.
    for name in ("use_sandbox", "execute_code_in_sandbox"):
        monkeypatch.setattr(CodeExecutionSandboxMixin, name, vars(CodeExecutionSandboxMixin)[name])


def test_evalscope_scores_a_coding_sample_by_running_it_in_the_sandbox(fake_sandbox):
    evalscope_harness.score_code_in_sandbox()
    config = TaskConfig(model="qwen", eval_type="mock_llm", datasets=["mbpp_plus"])
    adapter = get_benchmark("mbpp_plus", config=config)
    row = {"task_id": 1, "test_imports": [], "test_list": [ADD_TEST], "test": ""}
    sample = Sample(input="Add two numbers.", metadata=row)
    program = f"{ADD}\n{ADD_TEST}\n"
    fake_sandbox.statuses[program] = "ok"

    score = adapter.match_score(ADD, ADD, "", TaskState(model="qwen", sample=sample))

    assert score.value == {"acc": True}
    assert fake_sandbox.batches == [[program]]


def test_evalscope_reads_what_a_program_printed_in_the_sandbox(fake_sandbox):
    evalscope_harness.score_code_in_sandbox()
    adapter = get_benchmark("mbpp_plus", config=TaskConfig(model="qwen", eval_type="mock_llm"))
    fake_sandbox.statuses["print(2 + 2)"] = "ok"

    result = adapter.execute_code_in_sandbox("print(2 + 2)", timeout=6, language="python")

    assert result["status"] == "success"
    assert result["output"] == "4\n"
    assert adapter.execute_code_in_sandbox("echo 4", language="shell")["status"] == "error"
    assert fake_sandbox.batches == [["print(2 + 2)"]]

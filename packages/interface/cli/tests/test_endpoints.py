from typer.testing import CliRunner

from mlp_cli.main import app
from mlp_core import api_paths

from .conftest import TOKEN

KEY = "endpoint-key-of-chat"
URL = "https://platform.test/serving/0123456789abcdef0123456789abcdef/v1"
ENDPOINT = {
    "name": "chat",
    "owner": "shared",
    "model": "model:qwen-sft@1",
    "status": "running",
    "url": URL,
    "key": KEY,
    "created_at": "2026-10-01T08:30:00+00:00",
}


def mlp_endpoints(*args):
    return CliRunner().invoke(app, ["endpoints", *args])


def test_endpoints_lists_each_with_its_model_status_and_full_url(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (200, [ENDPOINT])

    result = mlp_endpoints()

    assert result.exit_code == 0, result.output
    row = result.output.splitlines()[1]
    assert row.split() == ["chat", "model:qwen-sft@1", "running", URL]


def test_endpoints_aligns_a_long_status_and_says_why_one_failed(logged_in, fake_api):
    waiting = {**ENDPOINT, "name": "queued", "status": "waiting for GPU"}
    failed = {**ENDPOINT, "status": "failed", "failure": "Out of GPU memory."}
    fake_api.answers[api_paths.ENDPOINTS] = (200, [waiting, failed])

    result = mlp_endpoints()

    assert result.exit_code == 0, result.output
    header, queued, chat = result.output.splitlines()[:3]
    assert header.index("URL") == queued.index(URL) == chat.index(URL)
    assert "chat failed: Out of GPU memory." in result.output
    assert "queued failed" not in result.output


def test_start_sends_the_model_and_serving_options_and_prints_the_url(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (201, {**ENDPOINT, "status": "pending"})

    result = mlp_endpoints(
        "start",
        "model:qwen-sft@1",
        "--name",
        "chat",
        "-o",
        "max_model_len=4096",
        "-o",
        "prefix_caching=false",
        "-o",
        "kv_cache_dtype=fp8",
    )

    assert result.exit_code == 0, result.output
    assert fake_api.received == [
        (
            api_paths.ENDPOINTS,
            {
                "name": "chat",
                "model": "model:qwen-sft@1",
                "max_model_len": 4096,
                "prefix_caching": False,
                "kv_cache_dtype": "fp8",
            },
        )
    ]
    assert f"OpenAI base URL: {URL}\n" in result.output
    assert "pending" in result.output


def test_a_rejected_start_prints_why(logged_in, fake_api):
    detail = [{"loc": ["body", "tensor_parallel_size"], "msg": "Extra inputs are not permitted"}]
    fake_api.answers[api_paths.ENDPOINTS] = (422, {"detail": detail})

    result = mlp_endpoints(
        "start", "hf:Qwen/Qwen3-0.6B", "--name", "chat", "-o", "tensor_parallel_size=2"
    )

    assert result.exit_code == 1
    assert "tensor_parallel_size" in result.output


def test_an_option_without_a_value_is_refused_before_calling_the_api(logged_in, fake_api):
    result = mlp_endpoints("start", "hf:Qwen/Qwen3-0.6B", "--name", "chat", "-o", "dtype")

    assert result.exit_code != 0
    assert fake_api.received == []


def test_stop_stops_the_endpoint(logged_in, fake_api):
    path = api_paths.STOP_ENDPOINT.format(name="chat")
    fake_api.answers[path] = (200, {"name": "chat", "status": "stopped"})

    result = mlp_endpoints("stop", "chat")

    assert result.exit_code == 0, result.output
    assert fake_api.received == [(path, b"")]
    assert "Stopped chat" in result.output


def test_restart_restarts_the_endpoint_and_prints_its_url(logged_in, fake_api):
    path = api_paths.RESTART_ENDPOINT.format(name="chat")
    fake_api.answers[path] = (200, {**ENDPOINT, "status": "pending"})

    result = mlp_endpoints("restart", "chat")

    assert result.exit_code == 0, result.output
    assert fake_api.received == [(path, b"")]
    assert "Restarted Endpoint chat (pending)" in result.output
    assert f"OpenAI base URL: {URL}\n" in result.output


def test_restart_sends_a_new_gpu_share(logged_in, fake_api):
    path = api_paths.RESTART_ENDPOINT.format(name="chat")
    fake_api.answers[path] = (200, {**ENDPOINT, "status": "pending"})

    result = mlp_endpoints("restart", "chat", "--gpu-memory-utilization", "0.6")

    assert result.exit_code == 0, result.output
    assert fake_api.received == [(path, {"gpu_memory_utilization": 0.6})]


def test_the_restart_help_explains_the_gpu_share(logged_in):
    result = mlp_endpoints("restart", "--help")

    assert "Too low and it fails at" in " ".join(result.output.split())


def test_restarting_a_running_endpoint_says_why_it_was_refused(logged_in, fake_api):
    detail = "Endpoint chat is running; stop it first"
    fake_api.answers[api_paths.RESTART_ENDPOINT.format(name="chat")] = (409, {"detail": detail})

    result = mlp_endpoints("restart", "chat")

    assert result.exit_code == 1
    assert detail in result.output


def test_delete_deletes_the_stopped_endpoint(logged_in, fake_api):
    path = api_paths.ENDPOINT.format(name="chat")
    fake_api.answers[path] = (204, b"")

    result = mlp_endpoints("delete", "chat")

    assert result.exit_code == 0, result.output
    assert fake_api.received == [(path, f"Bearer {TOKEN}")]
    assert "Deleted chat" in result.output


def test_deleting_a_running_endpoint_says_why_it_was_refused(logged_in, fake_api):
    detail = "Endpoint chat is running; stop it first"
    fake_api.answers[api_paths.ENDPOINT.format(name="chat")] = (409, {"detail": detail})

    result = mlp_endpoints("delete", "chat")

    assert result.exit_code == 1
    assert detail in result.output


def test_endpoints_send_the_login_token(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (200, [])

    result = mlp_endpoints()

    assert result.exit_code == 0, result.output
    assert fake_api.received == [(api_paths.ENDPOINTS, f"Bearer {TOKEN}")]


def test_key_prints_the_newest_endpoints_key(logged_in, fake_api):
    older = {**ENDPOINT, "status": "stopped", "key": "old-key"}
    fake_api.answers[api_paths.ENDPOINTS] = (200, [{**ENDPOINT, "status": "stopped"}, older])

    result = mlp_endpoints("key", "chat")

    assert result.exit_code == 0, result.output
    assert result.output == f"{KEY}\n"


def test_key_of_an_unknown_endpoint_says_so(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (200, [ENDPOINT])

    result = mlp_endpoints("key", "other")

    assert result.exit_code == 1
    assert "No Endpoint other" in result.output


def test_refresh_key_prints_the_new_key(logged_in, fake_api):
    path = api_paths.REFRESH_ENDPOINT_KEY.format(name="chat")
    fake_api.answers[path] = (200, {**ENDPOINT, "key": "new-key"})

    result = mlp_endpoints("refresh-key", "chat")

    assert result.exit_code == 0, result.output
    assert fake_api.received == [(path, b"")]
    assert "new-key" in result.output


DOCUMENT = {
    "name": "hours.pdf",
    "type": "pdf",
    "size": 2048,
    "pages": 3,
    "characters": 1200,
    "uploaded_by": "shared",
    "uploaded_at": "2026-11-30T08:30:00+00:00",
}


def test_documents_lists_an_endpoints_documents(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINT_DOCUMENTS.format(name="chat")] = (200, [DOCUMENT])

    result = mlp_endpoints("documents", "chat")

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[1].split() == [
        "hours.pdf",
        "pdf",
        "3",
        "2.0",
        "KB",
        "1200",
        "2026-11-30T08:30:00+00:00",
    ]


def test_documents_deletes_uploads_and_downloads_then_lists(
    logged_in, fake_api, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4 scan")
    documents = api_paths.ENDPOINT_DOCUMENTS.format(name="chat")
    one = api_paths.ENDPOINT_DOCUMENT.format(name="chat", document="old.md")
    fake_api.answers[documents] = (200, [DOCUMENT])
    fake_api.answers[one] = (204, b"")
    fake_api.answers[api_paths.ENDPOINT_DOCUMENT.format(name="chat", document="hours.pdf")] = (
        200,
        b"--- page 1 ---\nOpen at 9",
    )
    # The upload's answer, which the listing after it gets too.
    fake_api.answers[documents] = (
        201,
        [{**DOCUMENT, "name": "scan.pdf", "warnings": ["page 2 has no text; scanned?"]}],
    )

    result = mlp_endpoints(
        "documents", "chat", "--delete", "old.md", "--add", "scan.pdf", "--download", "hours.pdf"
    )

    assert result.exit_code == 0, result.output
    assert "Deleted old.md" in result.output
    assert "Uploaded scan.pdf: page 2 has no text; scanned?" in result.output
    assert (tmp_path / "hours.pdf.txt").read_text() == "--- page 1 ---\nOpen at 9"
    posted = [body for path, body in fake_api.received if path == documents and body]
    assert b'filename="scan.pdf"' in posted[0] and b"%PDF-1.4 scan" in posted[0]
    assert (one, f"Bearer {TOKEN}") in fake_api.received


PROFILED = {
    **ENDPOINT,
    "profile": {"tags": ["sql"], "notes": [{"label": "Strengths", "text": "Revenue SQL"}]},
    "derived": {"parameter_count": 7_615_616_512, "tools": True, "max_model_len": 32768},
}


def test_profile_adds_tags_and_notes_to_what_the_endpoint_has(logged_in, fake_api):
    path = api_paths.ENDPOINT_PROFILE.format(name="chat")
    fake_api.answers[api_paths.ENDPOINTS] = (200, [PROFILED])
    fake_api.answers[path] = (200, PROFILED)

    result = mlp_endpoints(
        "profile", "chat", "--tag", "warehouse", "--tag", "sql", "--note", "Language=English"
    )

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (
        path,
        {
            "tags": ["sql", "warehouse"],
            "notes": [
                {"label": "Strengths", "text": "Revenue SQL"},
                {"label": "Language", "text": "English"},
            ],
        },
    )


def test_profile_replaces_a_note_by_its_label_and_removes_tags_and_notes(logged_in, fake_api):
    path = api_paths.ENDPOINT_PROFILE.format(name="chat")
    fake_api.answers[api_paths.ENDPOINTS] = (200, [PROFILED])
    fake_api.answers[path] = (200, PROFILED)

    result = mlp_endpoints(
        "profile",
        "chat",
        "--remove-tag",
        "sql",
        "--note",
        "Strengths=Dashboards",
        "--remove-note",
        "Language",
    )

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (
        path,
        {"tags": [], "notes": [{"label": "Strengths", "text": "Dashboards"}]},
    )


def test_a_note_needs_a_label(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (200, [PROFILED])

    result = mlp_endpoints("profile", "chat", "--note", "no label")

    assert result.exit_code != 0
    assert "Label=text" in result.output


def test_show_prints_the_endpoint_its_profile_and_derived_facts(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (200, [PROFILED])

    result = mlp_endpoints("show", "chat")

    assert result.exit_code == 0, result.output
    for shown in (
        "model:qwen-sft@1",
        URL,
        "Tags: sql",
        "Strengths: Revenue SQL",
        "Parameters: 7.6B",
        "Calls tools: yes",
        "Max model length: 32768",
    ):
        assert shown in result.output

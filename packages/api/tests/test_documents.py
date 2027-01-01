import base64
import json
import sys
from datetime import timedelta
from urllib.parse import urlsplit

import pytest

from mlp_api.pipelines.hugging_face import HubModel
from mlp_core import api_paths, config

from .conftest import INTERNAL_TOKEN
from .test_endpoints import COMMIT, QWEN, delete_endpoint, restart, start, stop


@pytest.fixture
def qwen_on_the_hub(logged_in_api, hugging_face):
    hugging_face.models[QWEN] = HubModel(commit=COMMIT, needs_remote_code=False, model_type="qwen3")


def upload(api, *files, endpoint="chat"):
    """Uploads (name, content) pairs as one multipart request."""
    parts = [("files", (name, content)) for name, content in files]
    return api.post(api_paths.ENDPOINT_DOCUMENTS.format(name=endpoint), files=parts)


def pdf_of(pages: list[str]) -> bytes:
    """A PDF with one page per text, each of its lines a line on the page; "" gives a page
    without text, as a scanned one would be."""
    # 1. The catalog, the page tree (filled in last) and the font, then each page's text and page.
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    for text in pages:
        escaped = [
            line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            for line in text.splitlines()
        ]
        shown = " ".join(f"({line}) '" for line in escaped)
        stream = f"BT /F1 11 Tf 14 TL 72 760 Td {shown} ET" if escaped else ""
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    # 2. The objects, and the cross-reference table of where each starts.
    pdf, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF\n"
    return pdf + f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}{trailer}".encode()


def listed(api, endpoint="chat") -> dict:
    response = api.get(api_paths.ENDPOINT_DOCUMENTS.format(name=endpoint))
    assert response.status_code == 200, response.text
    return {found["name"]: found for found in response.json()}


def download(api, document, endpoint="chat"):
    return api.get(api_paths.ENDPOINT_DOCUMENT.format(name=endpoint, document=document))


def handed_to_proxy(api, chat: dict) -> dict:
    """What the Endpoint Key check tells the proxy about the Endpoint."""
    headers = {
        "X-Forwarded-Uri": f"{urlsplit(chat['url']).path}/chat/completions",
        "Authorization": f"Bearer {chat['key']}",
    }
    checked = api.get(api_paths.VERIFY_ENDPOINT_KEY, headers=headers)
    return json.loads(base64.b64decode(checked.headers["x-mlp-harnesses"]))


def test_a_text_file_and_a_pdf_are_stored_as_text_with_their_metadata(
    logged_in_api, qwen_on_the_hub
):
    start(logged_in_api)
    pdf = pdf_of(["Opening hours", "Closed on Sundays\nOpen at 9"])

    response = upload(logged_in_api, ("faq.md", b"# FAQ\nYes."), ("hours.pdf", pdf))

    assert response.status_code == 201, response.text
    assert [found["warnings"] for found in response.json()] == [[], []]
    documents = listed(logged_in_api)
    assert documents["faq.md"] | {"uploaded_at": None} == {
        "name": "faq.md",
        "type": "text",
        "size": 10,
        "pages": None,
        "characters": 10,
        "uploaded_by": config.OWNER,
        "uploaded_at": None,
    }
    assert (documents["hours.pdf"]["type"], documents["hours.pdf"]["pages"]) == ("pdf", 2)
    assert documents["hours.pdf"]["size"] == len(pdf)
    text = download(logged_in_api, "hours.pdf")
    assert text.text == (
        "--- page 1 ---\nOpening hours\n--- page 2 ---\nClosed on Sundays\nOpen at 9"
    )
    assert 'filename="hours.pdf.txt"' in text.headers["content-disposition"]
    assert download(logged_in_api, "faq.md").text == "# FAQ\nYes."


def test_a_pdf_with_pages_without_text_uploads_with_a_warning_naming_them(
    logged_in_api, qwen_on_the_hub
):
    start(logged_in_api)

    response = upload(logged_in_api, ("scan.pdf", pdf_of(["Cover", "", "", "", "Back", ""])))

    assert response.status_code == 201, response.text
    assert response.json()[0]["warnings"] == ["pages 2–4 and 6 have no text; scanned?"]


@pytest.mark.parametrize(
    ("name", "content"),
    [("photo.png", b"\x89PNG\r\n\x1a\n\x00\x00"), ("logo.svg", b"<svg></svg>"), ("a.bin", b"\xff")],
)
def test_images_and_files_that_are_no_text_are_refused(
    logged_in_api, qwen_on_the_hub, name, content
):
    start(logged_in_api)

    response = upload(logged_in_api, (name, content))

    assert response.status_code == 422
    assert listed(logged_in_api) == {}


def test_a_pdf_the_parser_cant_read_in_time_is_refused_and_the_api_keeps_serving(
    logged_in_api, qwen_on_the_hub, monkeypatch
):
    start(logged_in_api)
    monkeypatch.setattr(config, "DOCUMENT_PDF_TIMEOUT", timedelta(milliseconds=1))

    response = upload(logged_in_api, ("slow.pdf", pdf_of(["Text"])))

    assert response.status_code == 422
    assert "couldn't read this PDF" in response.json()["detail"]
    assert listed(logged_in_api) == {}


@pytest.mark.skipif(sys.platform == "win32", reason="memory caps need Linux")
def test_a_pdf_that_bloats_the_parser_is_refused(logged_in_api, qwen_on_the_hub, monkeypatch):
    start(logged_in_api)
    monkeypatch.setattr(config, "DOCUMENT_PDF_MEMORY_MB", 1)

    response = upload(logged_in_api, ("big.pdf", pdf_of(["Text"])))

    assert response.status_code == 422
    assert "couldn't read this PDF" in response.json()["detail"]


def test_a_broken_pdf_is_refused(logged_in_api, qwen_on_the_hub):
    start(logged_in_api)

    response = upload(logged_in_api, ("broken.pdf", b"%PDF-1.4 nothing else"))

    assert response.status_code == 422


def test_the_same_name_replaces_a_document_and_each_change_is_handed_to_the_proxy(
    logged_in_api, qwen_on_the_hub
):
    chat = start(logged_in_api).json()
    before = handed_to_proxy(logged_in_api, chat)["documents_version"]

    upload(logged_in_api, ("faq.md", b"old"))
    first = handed_to_proxy(logged_in_api, chat)["documents_version"]
    upload(logged_in_api, ("faq.md", b"new"), ("other.txt", b"x"))
    second = handed_to_proxy(logged_in_api, chat)["documents_version"]
    deleted = logged_in_api.delete(
        api_paths.ENDPOINT_DOCUMENT.format(name="chat", document="faq.md")
    )
    third = handed_to_proxy(logged_in_api, chat)["documents_version"]
    logged_in_api.delete(api_paths.ENDPOINT_DOCUMENT.format(name="chat", document="other.txt"))

    assert before is None
    assert len({first, second, third}) == 3
    assert deleted.status_code == 204
    assert list(listed(logged_in_api)) == []
    # With no Document left, the proxy has none to fetch.
    assert handed_to_proxy(logged_in_api, chat)["documents_version"] is None


def test_the_proxy_reads_every_documents_text_with_the_internal_token(
    logged_in_api, qwen_on_the_hub, api
):
    chat = start(logged_in_api).json()
    upload(logged_in_api, ("faq.md", b"Yes."), ("hours.pdf", pdf_of(["Open at 9"])))
    path = api_paths.ENDPOINT_DOCUMENT_TEXTS.format(name="chat")

    refused = api.get(path, headers={"Authorization": "Bearer wrong"})
    read = api.get(path, headers={"Authorization": f"Bearer {INTERNAL_TOKEN}"})

    assert refused.status_code == 401
    assert read.json() == {
        "version": handed_to_proxy(logged_in_api, chat)["documents_version"],
        "documents": [
            {"name": "faq.md", "pages": None, "size": 4, "text": "Yes."},
            {
                "name": "hours.pdf",
                "pages": 1,
                "size": read.json()["documents"][1]["size"],
                "text": "--- page 1 ---\nOpen at 9",
            },
        ],
    }


def test_limits_per_file_and_per_endpoint_answer_413(logged_in_api, qwen_on_the_hub, monkeypatch):
    start(logged_in_api)
    monkeypatch.setattr(config, "DOCUMENT_MAX_BYTES", 10)
    monkeypatch.setattr(config, "DOCUMENTS_MAX_BYTES_PER_ENDPOINT", 15)

    too_large = upload(logged_in_api, ("big.txt", b"x" * 11))
    first = upload(logged_in_api, ("a.txt", b"x" * 10))
    over_the_endpoint = upload(logged_in_api, ("b.txt", b"x" * 6))
    replacing = upload(logged_in_api, ("a.txt", b"x" * 10))

    assert (too_large.status_code, over_the_endpoint.status_code) == (413, 413)
    assert (first.status_code, replacing.status_code) == (201, 201)
    assert list(listed(logged_in_api)) == ["a.txt"]


def test_documents_survive_stop_and_restart_and_go_with_the_endpoint(
    logged_in_api, qwen_on_the_hub
):
    start(logged_in_api)
    upload(logged_in_api, ("faq.md", b"Yes."))
    stop(logged_in_api)
    stopped = upload(logged_in_api, ("hours.md", b"9 to 5"))
    restart(logged_in_api)

    kept = list(listed(logged_in_api))
    stop(logged_in_api)
    delete_endpoint(logged_in_api)
    start(logged_in_api)

    assert stopped.status_code == 201
    assert kept == ["faq.md", "hours.md"]
    assert listed(logged_in_api) == {}


def test_an_unknown_endpoint_or_document_is_not_found(logged_in_api, qwen_on_the_hub):
    start(logged_in_api)

    assert upload(logged_in_api, ("a.md", b"x"), endpoint="other").status_code == 404
    assert download(logged_in_api, "missing.md").status_code == 404
    deleted = logged_in_api.delete(api_paths.ENDPOINT_DOCUMENT.format(name="chat", document="x"))
    assert deleted.status_code == 404

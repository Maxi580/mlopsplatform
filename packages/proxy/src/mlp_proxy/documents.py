import os
import re
from dataclasses import dataclass, field
from functools import cached_property

import httpx2 as httpx
from pydantic_ai import Tool
from rank_bm25 import BM25Okapi

from mlp_core import api_paths, config
from mlp_proxy.document_tools import DocumentTools, described
from mlp_proxy.endpoint_harnesses import EndpointHarnesses

client = httpx.AsyncClient(timeout=30)
# Endpoint name -> its Documents as last read; read again once the Endpoint Key check names
# another version.
cached: dict[str, "EndpointDocuments"] = {}
# vLLM's URL -> its context window in tokens, read once.
max_model_lens: dict[str, int] = {}
PAGE_LINE = re.compile(re.escape(config.DOCUMENT_PAGE_LINE).replace(r"\{page\}", r"(\d+)"))


@dataclass
class Document:
    name: str
    pages: int | None
    size: int
    text: str

    @cached_property
    def lines(self) -> list[str]:
        return self.text.splitlines()

    @cached_property
    def line_pages(self) -> list[int | None]:
        """Each line's page, from the page line at or before it."""
        page, found = None, []
        for line in self.lines:
            if matched := PAGE_LINE.fullmatch(line):
                page = int(matched[1])
            found.append(page)
        return found


@dataclass
class EndpointDocuments:
    version: str | None
    documents: list[Document] = field(default_factory=list)

    @cached_property
    def passages(self) -> list[tuple[Document, int | None, str]]:
        """Each Document cut at lines into passages of about the passage size, with their page."""
        found = []
        for document in self.documents:
            text, page = "", None
            for line, line_page in zip(document.lines, document.line_pages, strict=True):
                if PAGE_LINE.fullmatch(line):
                    continue
                if not text:
                    page = line_page
                text += line + "\n"
                if len(text) >= config.DOCUMENT_PASSAGE_CHARACTERS:
                    found.append((document, page, text.strip()))
                    text = ""
            if text.strip():
                found.append((document, page, text.strip()))
        return found

    @cached_property
    def index(self) -> BM25Okapi:
        return BM25Okapi([words(text) for _, _, text in self.passages])


async def with_documents(
    chat: bool, request: dict, endpoint: EndpointHarnesses, upstream: str
) -> tuple[dict, list[Tool]]:
    """The request with the Endpoint's Documents for its model, and the file tools it may call."""
    # 1. Its Documents at the version the Endpoint Key check named, and the room they may take.
    if not endpoint.documents_version:
        return request, []
    found = await endpoint_documents(endpoint)
    if not found.documents:
        return request, []
    budget = (
        await max_model_len(upstream)
        * config.DOCUMENT_PROMPT_SHARE
        * config.DOCUMENT_CHARACTERS_PER_TOKEN
    )

    # 2. All of them, while they fit.
    if sum(len(document.text) for document in found.documents) <= budget:
        shown = "".join(
            f'<document name="{document.name}">\n{document.text}\n</document>\n'
            for document in found.documents
        )
        return with_prompt_text(request, f"<documents>\n{shown}</documents>"), []

    # 3. Too long, on an Endpoint whose vLLM reads tool calls: their list, and the file tools.
    if chat and endpoint.tool_parser:
        listed = [f"- {described(document)}" for document in found.documents]
        more = len(listed) - config.DOCUMENTS_LISTED
        listed = listed[: config.DOCUMENTS_LISTED] + ([f"…and {more} more"] if more > 0 else [])
        text = "\n".join(
            [
                "<documents>",
                "These documents are too long to show here. Use list_documents, "
                "grep_documents and read_document.",
                *listed,
                "</documents>",
            ]
        )
        return with_prompt_text(request, text), DocumentTools(found.documents).tools()

    # 4. Else the passages that match the question best.
    return with_prompt_text(request, best_passages(found, question(request))), []


async def endpoint_documents(endpoint: EndpointHarnesses) -> EndpointDocuments:
    """The Endpoint's Documents, read from the API unless the cached ones are its version."""
    found = cached.get(endpoint.endpoint)
    if found is None or found.version != endpoint.documents_version:
        path = api_paths.ENDPOINT_DOCUMENT_TEXTS.format(name=endpoint.endpoint)
        headers = {"authorization": f"Bearer {os.environ[config.INTERNAL_TOKEN_ENV]}"}
        response = await client.get(f"{os.environ['API_URL']}{path}", headers=headers)
        response.raise_for_status()
        read = response.json()
        found = EndpointDocuments(read["version"], [Document(**d) for d in read["documents"]])
        cached[endpoint.endpoint] = found
    return found


async def max_model_len(upstream: str) -> int:
    if upstream not in max_model_lens:
        response = await client.get(f"{upstream}/v1/models")
        response.raise_for_status()
        max_model_lens[upstream] = response.json()["data"][0]["max_model_len"]
    return max_model_lens[upstream]


def best_passages(found: EndpointDocuments, query: str) -> str:
    """The passages BM25 ranks best for the query, each with its Document and page."""
    scores = found.index.get_scores(words(query))
    ranked = sorted(range(len(scores)), key=lambda index: -scores[index])
    shown = []
    for index in ranked[: config.DOCUMENT_PASSAGES]:
        document, page, text = found.passages[index]
        where = f'document="{document.name}"' + (f' page="{page}"' if page else "")
        shown.append(f"<passage {where}>\n{text}\n</passage>")
    passages = "\n".join(shown)
    return f"<documents>\nThese passages of the documents may help:\n{passages}\n</documents>"


def question(request: dict) -> str:
    """What to search for: the last two user messages, or the prompt."""
    if "messages" not in request:
        prompt = request.get("prompt")
        return prompt if isinstance(prompt, str) else ""
    asked = [message for message in request["messages"] if message.get("role") == "user"]
    return "\n".join(text_of(message.get("content")) for message in asked[-2:])


def with_prompt_text(request: dict, text: str) -> dict:
    """A chat with the text at the end of its system prompt, a completion with it before its
    prompt."""
    if "messages" not in request:
        prompt = request.get("prompt")
        return {**request, "prompt": f"{text}\n\n{prompt}"} if isinstance(prompt, str) else request
    messages = list(request["messages"])
    first = messages[0] if messages else {}
    if first.get("role") == "system" and isinstance(first.get("content"), str):
        messages[0] = {**first, "content": f"{first['content']}\n\n{text}"}
    else:
        messages.insert(0, {"role": "system", "content": text})
    return {**request, "messages": messages}


def text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if part.get("type") == "text")
    return content or ""


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

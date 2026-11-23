import ipaddress
import socket
from urllib.parse import urlsplit

import httpx2 as httpx
import markdownify
from readabilipy.simple_json import simple_json_from_html_string

from harness import tool

# HTML becomes Markdown as in the official `mcp-server-fetch`, without Node for Readability.
TIMEOUT_SECONDS = 20
MAX_BYTES = 5 * 2**20


@tool
def fetch_url(url: str, max_length: int = 20000) -> str:
    """Reads a public web page and returns its main content as Markdown.

    Args:
        url: The http or https URL of the page.
        max_length: How many characters of the page to return at most.
    """
    # 1. Only public addresses: never the cluster, the machine or a private network.
    refuse_private_address(url)

    # 2. The page up to the size cap; a redirect goes back to the model, to be checked again.
    content = bytearray()
    with httpx.stream("GET", url, timeout=TIMEOUT_SECONDS, follow_redirects=False) as response:
        if response.is_redirect:
            return f"The page redirects to {response.headers.get('location')}; fetch that URL."
        response.raise_for_status()
        for chunk in response.iter_bytes():
            content += chunk
            if len(content) > MAX_BYTES:
                break
    text = content.decode(response.encoding or "utf-8", errors="replace")

    # 3. HTML as Markdown, anything else as it is.
    if "html" in response.headers.get("content-type", ""):
        article = simple_json_from_html_string(text, use_readability=False)
        text = markdownify.markdownify(article["content"] or text, heading_style="ATX")
    return text[:max_length]


def refuse_private_address(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Only http and https URLs can be fetched")
    for info in socket.getaddrinfo(parts.hostname, parts.port or 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError(f"{parts.hostname} is a private or local address")

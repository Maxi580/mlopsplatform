import os

import httpx2 as httpx

from harness import tool

# The platform's own SearXNG, which only the Runner reaches.
SEARXNG_URL = os.environ["SEARXNG_URL"]


@tool
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Searches the web and returns the top results with their title, URL and a snippet.

    Args:
        query: What to search for, as you would type it into a search engine.
        max_results: How many results to return, at most 20.
    """
    response = httpx.get(f"{SEARXNG_URL}/search", params={"q": query, "format": "json"}, timeout=20)
    response.raise_for_status()
    results = response.json()["results"][: min(max_results, 20)]
    return [
        {"title": found.get("title"), "url": found.get("url"), "snippet": found.get("content")}
        for found in results
    ]

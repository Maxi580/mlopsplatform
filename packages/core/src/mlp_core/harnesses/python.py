import os

import httpx2 as httpx

from harness import tool

# The Sandbox runs each piece of code in a fresh process without network, files or state.
SANDBOX_URL = os.environ["SANDBOX_URL"]


@tool
def run_python(code: str) -> dict:
    """Runs Python code in a sandbox and returns its status and what it printed.

    Only the standard library is there, with no network, no files and no state between runs, and
    each run has a time and memory limit. Print what you want to see.

    Args:
        code: A complete Python script.
    """
    response = httpx.post(f"{SANDBOX_URL}/snippets", json=[{"code": code}], timeout=120)
    response.raise_for_status()
    return response.json()[0]

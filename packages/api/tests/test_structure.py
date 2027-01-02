import ast
from pathlib import Path

import pytest

import mlp_api
from mlp_api.app import app

ROOT = Path(mlp_api.__file__).parent
DOMAINS = {"finetuning", "serving"}


@pytest.mark.parametrize(
    ("directory", "forbidden"),
    [
        ("finetuning", {"serving"}),
        ("serving", {"finetuning"}),
        ("gpu", DOMAINS),
        ("auth", DOMAINS),
        ("storage", DOMAINS),
    ],
)
def test_finetuning_and_serving_only_share_what_is_below_both(directory, forbidden):
    files = list((ROOT / directory).rglob("*.py"))
    found = {
        f"{path.relative_to(ROOT)} imports {name}"
        for path in files
        for name in imported_names(path)
        if name.startswith(tuple(f"mlp_api.{domain}" for domain in forbidden))
    }

    assert files
    assert not found


def imported_names(path: Path) -> list[str]:
    """Every module and name the file imports, as `module.name`."""
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def test_openapi_groups_the_routes_by_their_part_of_the_api():
    for path, methods in app.openapi()["paths"].items():
        for method in methods.values():
            [tag] = method["tags"]
            assert path.startswith((f"/api/{tag}", f"/{tag}")) or (
                tag == "serving" and path.startswith("/auth/verify-")
            ), path

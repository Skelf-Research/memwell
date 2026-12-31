"""Keep the MCP registry metadata in sync with the package and README."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _server() -> dict:
    return json.loads((ROOT / "server.json").read_text(encoding="utf-8"))


def test_server_json_version_matches_package() -> None:
    server = _server()
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', pyproject, flags=re.MULTILINE)
    assert match is not None
    assert server["version"] == match.group(1)
    assert server["packages"][0]["version"] == match.group(1)


def test_readme_carries_registry_name() -> None:
    server = _server()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"<!-- mcp-name: {server['name']} -->" in readme


def test_package_runs_the_mcp_subcommand() -> None:
    package = _server()["packages"][0]
    assert package["registryType"] == "pypi"
    assert package["identifier"] == "memwell"
    assert package["runtimeHint"] == "uvx"
    assert package["transport"] == {"type": "stdio"}
    assert package["runtimeArguments"] == [
        {"type": "named", "name": "--from", "value": "memwell[mcp]"}
    ]
    assert package["packageArguments"] == [{"type": "positional", "value": "mcp"}]

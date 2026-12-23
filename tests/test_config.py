"""Environment settings fail early with actionable diagnostics."""

from unittest.mock import Mock

import pytest

from memwell.cli import main
from memwell.config import Settings


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    import os

    for name in os.environ:
        if name.startswith("MEMWELL_"):
            monkeypatch.delenv(name)


def test_defaults_validate():
    settings = Settings.from_env()
    settings.validate()
    assert settings.port == 8000


@pytest.mark.parametrize(
    "name",
    ["MEMWELL_PORT", "MEMWELL_HASH_DIMENSIONS", "MEMWELL_CHUNK_SIZE", "MEMWELL_CHUNK_OVERLAP"],
)
def test_invalid_integer_names_variable(name, monkeypatch):
    monkeypatch.setenv(name, "abc")
    with pytest.raises(ValueError, match=name):
        Settings.from_env()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MEMWELL_PORT", "0"),
        ("MEMWELL_PORT", "65536"),
        ("MEMWELL_HASH_DIMENSIONS", "7"),
        ("MEMWELL_CHUNK_SIZE", "0"),
        ("MEMWELL_CHUNK_SIZE", "-1"),
        ("MEMWELL_CHUNK_OVERLAP", "-1"),
        ("MEMWELL_CHUNK_OVERLAP", "1000"),
        ("MEMWELL_CHUNK_OVERLAP", "1001"),
    ],
)
def test_invalid_ranges(name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        Settings.from_env()


@pytest.mark.parametrize("port", [1, 65535])
def test_valid_boundaries(port, monkeypatch):
    monkeypatch.setenv("MEMWELL_PORT", str(port))
    monkeypatch.setenv("MEMWELL_HASH_DIMENSIONS", "8")
    monkeypatch.setenv("MEMWELL_CHUNK_SIZE", "1")
    monkeypatch.setenv("MEMWELL_CHUNK_OVERLAP", "0")
    assert Settings.from_env().port == port


@pytest.mark.parametrize("command", ["serve", "mcp"])
def test_cli_reports_invalid_settings(command, monkeypatch, capsys):
    monkeypatch.setenv("MEMWELL_PORT", "abc")
    server = Mock()
    monkeypatch.setattr("uvicorn.run", server)
    with pytest.raises(SystemExit) as exc:
        main([command])
    assert exc.value.code == 2
    server.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "MEMWELL_PORT" in captured.err
    assert "Traceback" not in captured.err

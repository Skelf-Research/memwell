"""Offline tests for the optional memwell MCP server (`memwell mcp`)."""

from __future__ import annotations

import asyncio
import builtins
import importlib
import importlib.util
import json
import sys
from typing import Any

import httpx
import pytest

from memwell.config import Settings
from memwell.embeddings import HashEmbedder
from memwell.store import Store

Client = pytest.importorskip("mcp", reason="requires memwell[mcp]").Client


def _result_value(call_result: Any) -> Any:
    """Extract the returned Python value from an MCP v2 CallToolResult."""
    assert not call_result.is_error, [b.text for b in call_result.content]
    assert call_result.structured_content is not None
    if "result" in call_result.structured_content:
        return call_result.structured_content["result"]
    return call_result.structured_content


def test_optional_import_isolation_and_clear_error(monkeypatch, capsys):
    """Core package and CLI import without mcp; missing extra reports clear install hint on stderr."""
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "mcp" or name.startswith("mcp.") or name == "memwell.mcp"
    }
    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "mcp" or name.startswith("mcp."):
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real_import(name, globals, locals, fromlist, level)

    try:
        for name in saved_modules:
            sys.modules.pop(name, None)
        monkeypatch.setattr(builtins, "__import__", blocked_import)

        importlib.reload(sys.modules["memwell"])
        cli = importlib.import_module("memwell.cli")
        importlib.reload(cli)
        assert "mcp" not in sys.modules

        with pytest.raises(ImportError, match=r"memwell\[mcp\]"):
            importlib.import_module("memwell.mcp")

        with pytest.raises(SystemExit) as exit_info:
            cli.main(["mcp"])
        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "memwell[mcp]" in captured.err
    finally:
        monkeypatch.undo()
        sys.modules.pop("memwell.mcp", None)
        sys.modules.update(saved_modules)


def test_local_list_includes_incompatible_embedder(tmp_path):
    from memwell.mcp import create_mcp_server

    old_store = Store(tmp_path, HashEmbedder(128))
    try:
        old = old_store.create("old", "Earlier data").info()
    finally:
        old_store.close()

    async def list_collections():
        server = create_mcp_server(
            settings=Settings(data_dir=str(tmp_path)), embedder=HashEmbedder(64)
        )
        async with Client(server) as client:
            reply = await client.call_tool("list_collections", {})
            assert _result_value(reply) == [{**old, "count": None, "usable": False}]

    asyncio.run(list_collections())


def test_local_in_process_tools_annotations_and_persistence(tmp_path):
    """In-memory MCP Client exercises remember, recall, forget, list_collections, and persistence."""
    from memwell.mcp import create_mcp_server

    settings = Settings(data_dir=str(tmp_path), chunk_size=120, chunk_overlap=20)
    server = create_mcp_server(settings=settings, embedder=HashEmbedder(128))

    async def exercise():
        async with Client(server) as client:
            listing = await client.list_tools()
            tools = {t.name: t for t in listing.tools}
            assert set(tools) == {"remember", "recall", "forget", "list_collections"}
            assert tools["recall"].annotations is not None
            assert tools["recall"].annotations.read_only_hint is True
            assert tools["recall"].annotations.destructive_hint is False
            assert tools["list_collections"].annotations is not None
            assert tools["list_collections"].annotations.read_only_hint is True
            assert tools["list_collections"].annotations.destructive_hint is False
            assert tools["forget"].annotations is not None
            assert tools["forget"].annotations.destructive_hint is True
            assert tools["forget"].annotations.read_only_hint is False
            assert tools["remember"].annotations is not None
            assert tools["remember"].annotations.read_only_hint is False
            assert tools["remember"].annotations.destructive_hint is False

            assert _result_value(await client.call_tool("list_collections", {})) == []

            ids_a = _result_value(
                await client.call_tool(
                    "remember",
                    {
                        "text": "Alice prefers green tea in the morning",
                        "metadata": {"user": "alice", "kind": "preference"},
                    },
                )
            )
            assert isinstance(ids_a, list) and len(ids_a) == 1 and isinstance(ids_a[0], int)

            ids_b = _result_value(
                await client.call_tool(
                    "remember",
                    {
                        "text": "Bob drinks black coffee every day",
                        "metadata": {"user": "bob", "kind": "habit"},
                        "document_id": "bob-doc",
                    },
                )
            )
            assert len(ids_b) == 1

            # Long text chunks into multiple IDs under one document_id.
            long_text = " ".join(f"Detail {i} about Lisbon travel plans." for i in range(25))
            chunk_ids = _result_value(
                await client.call_tool(
                    "remember",
                    {"text": long_text, "collection": "trips", "document_id": "lisbon-1"},
                )
            )
            assert len(chunk_ids) > 1

            # recall returns {id, text, metadata, score} and respects k, mode, and filter.
            hits = _result_value(
                await client.call_tool(
                    "recall",
                    {"query": "green tea morning", "k": 1, "mode": "hybrid"},
                )
            )
            assert len(hits) == 1
            assert set(hits[0]) == {"id", "text", "metadata", "score"}
            assert hits[0]["id"] == ids_a[0]
            assert "green tea" in hits[0]["text"]
            assert hits[0]["metadata"] == {"user": "alice", "kind": "preference"}
            assert isinstance(hits[0]["score"], float)

            filtered = _result_value(
                await client.call_tool(
                    "recall",
                    {"query": "drinks", "k": 5, "mode": "vector", "filter": {"user": "bob"}},
                )
            )
            assert [h["id"] for h in filtered] == ids_b

            kw_hits = _result_value(
                await client.call_tool(
                    "recall",
                    {"query": "coffee", "k": 2, "mode": "keyword"},
                )
            )
            assert [h["id"] for h in kw_hits] == ids_b

            cols = _result_value(await client.call_tool("list_collections", {}))
            by_name = {c["name"]: c for c in cols}
            assert set(by_name) == {"default", "trips"}
            assert by_name["default"]["count"] == 2
            assert by_name["trips"]["count"] == len(chunk_ids)

            # forget by ids and by document_id.
            deleted_one = _result_value(
                await client.call_tool("forget", {"collection": "default", "ids": ids_a})
            )
            assert deleted_one == 1
            after_del = _result_value(
                await client.call_tool(
                    "recall",
                    {"query": "green tea", "k": 5, "filter": {"user": "alice"}},
                )
            )
            assert after_del == []

            deleted_doc = _result_value(
                await client.call_tool("forget", {"collection": "trips", "document_id": "lisbon-1"})
            )
            assert deleted_doc == len(chunk_ids)

        # Re-entering Client(server) verifies lifespan cleanly closed & reopens persisted Store.
        async with Client(server) as client2:
            cols2 = _result_value(await client2.call_tool("list_collections", {}))
            by_name2 = {c["name"]: c for c in cols2}
            assert by_name2["default"]["count"] == 1
            assert by_name2["trips"]["count"] == 0

    asyncio.run(exercise())


def test_local_errors_return_clear_tool_errors(tmp_path):
    """Unknown collection, empty inputs, and missing forget criteria return ToolError without crashing."""
    from memwell.mcp import create_mcp_server

    with pytest.raises(ValueError, match="collection"):
        create_mcp_server(
            settings=Settings(data_dir=str(tmp_path)),
            embedder=HashEmbedder(64),
            default_collection="../escape",
        )

    server = create_mcp_server(settings=Settings(data_dir=str(tmp_path)), embedder=HashEmbedder(64))

    async def exercise():
        async with Client(server) as client:
            # Unknown collection on recall and forget.
            r_missing = await client.call_tool(
                "recall", {"query": "anything", "collection": "unknown"}
            )
            assert r_missing.is_error
            assert "not found" in r_missing.content[0].text.lower()

            f_missing = await client.call_tool("forget", {"collection": "unknown", "ids": [1]})
            assert f_missing.is_error
            assert "not found" in f_missing.content[0].text.lower()

            # Invalid collection name on remember.
            bad_col = await client.call_tool("remember", {"text": "hi", "collection": "../escape"})
            assert bad_col.is_error

            # Empty text / empty query / bad k / forget without criteria.
            empty_text = await client.call_tool("remember", {"text": "   "})
            assert empty_text.is_error

            ids = _result_value(await client.call_tool("remember", {"text": "valid note"}))
            assert len(ids) == 1

            mixed = await client.call_tool(
                "forget", {"collection": "default", "ids": ids, "document_id": "other"}
            )
            assert mixed.is_error
            assert len(_result_value(await client.call_tool("recall", {"query": "valid"}))) == 1

            empty_query = await client.call_tool("recall", {"query": "  "})
            assert empty_query.is_error

            bad_k = await client.call_tool("recall", {"query": "valid", "k": 0})
            assert bad_k.is_error

            bad_filter = await client.call_tool(
                "recall", {"query": "valid", "filter": {"bad key!": "x"}}
            )
            assert bad_filter.is_error

            empty_forget = await client.call_tool("forget", {"collection": "default"})
            assert empty_forget.is_error
            assert "ids" in empty_forget.content[0].text.lower()

            # Server remains healthy after errors.
            ok = _result_value(await client.call_tool("recall", {"query": "valid note"}))
            assert len(ok) == 1

    asyncio.run(exercise())


def test_default_collection_and_caller_owned_store(tmp_path):
    """--collection default applies to remember/recall; caller-owned Store is never closed by server."""
    from memwell.mcp import create_mcp_server

    store = Store(tmp_path, HashEmbedder(64))
    try:
        server = create_mcp_server(store=store, default_collection="notes")

        async def exercise():
            async with Client(server) as client:
                tools = {t.name: t for t in (await client.list_tools()).tools}
                assert (
                    tools["remember"].input_schema["properties"]["collection"]["default"] == "notes"
                )
                assert (
                    tools["recall"].input_schema["properties"]["collection"]["default"] == "notes"
                )

                ids = _result_value(await client.call_tool("remember", {"text": "Use sqlite WAL"}))
                assert len(ids) == 1
                hits = _result_value(await client.call_tool("recall", {"query": "sqlite WAL"}))
                assert hits[0]["id"] == ids[0]

        asyncio.run(exercise())
        # Caller-owned store remains open after server lifespan exit.
        assert store.list() == ["notes"]
        assert store.get("notes").info()["count"] == 1
    finally:
        store.close()


@pytest.mark.parametrize("use_fallback_httpx", [False, True])
def test_remote_mode_with_mock_transport_and_api_key(monkeypatch, use_fallback_httpx):
    """Remote --url mode talks over HTTP with Bearer auth, handles errors, and works with or without memwell-client."""
    from memwell.mcp import create_mcp_server

    requests_log: list[tuple[str, str, dict[str, str], Any, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        requests_log.append(
            (
                request.method,
                request.url.path,
                dict(request.url.params),
                body,
                request.headers.get("authorization"),
            )
        )
        if request.headers.get("authorization") != "Bearer test-secret":
            return httpx.Response(401, json={"detail": "Missing or invalid API key"})
        path = request.url.path
        if path == "/v1/collections" and request.method == "GET":
            return httpx.Response(
                200, json={"collections": [{"name": "team", "count": 1, "embedder": "hash"}]}
            )
        if path == "/v1/collections/team/memories" and request.method == "POST":
            return httpx.Response(
                201,
                json={"memories": [{"id": 7, "text": body["items"][0]["text"], "metadata": {}}]},
            )
        if path == "/v1/collections/team/search" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 7,
                            "text": "Ship release on Friday",
                            "metadata": {"area": "ops"},
                            "score": 0.91,
                            "scores": {"vector": 0.91},
                        }
                    ]
                },
            )
        if path == "/v1/collections/team/delete" and request.method == "POST":
            return httpx.Response(200, json={"deleted": 1})
        if path.startswith("/v1/collections/missing/"):
            return httpx.Response(404, json={"detail": "Collection 'missing' not found"})
        if path == "/v1/collections/down/search":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(404, json={"detail": "Not found"})

    if use_fallback_httpx:
        real_import = builtins.__import__

        def block_client(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "memwell_client" or name.startswith("memwell_client."):
                raise ModuleNotFoundError("No module named 'memwell_client'", name="memwell_client")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", block_client)

    server = create_mcp_server(
        url="http://mw.test/",
        api_key="test-secret",
        default_collection="team",
        transport=httpx.MockTransport(handler),
    )

    async def exercise():
        async with Client(server) as client:
            ids = _result_value(
                await client.call_tool(
                    "remember",
                    {
                        "text": "Ship release on Friday",
                        "metadata": {"area": "ops"},
                        "document_id": "rel-1",
                    },
                )
            )
            assert ids == [7]

            hits = _result_value(
                await client.call_tool(
                    "recall",
                    {
                        "query": "release Friday",
                        "k": 3,
                        "mode": "vector",
                        "filter": {"area": "ops"},
                    },
                )
            )
            assert hits == [
                {
                    "id": 7,
                    "text": "Ship release on Friday",
                    "metadata": {"area": "ops"},
                    "score": 0.91,
                }
            ]

            cols = _result_value(await client.call_tool("list_collections", {}))
            assert cols == [{"name": "team", "count": 1, "embedder": "hash"}]

            deleted = _result_value(
                await client.call_tool("forget", {"collection": "team", "document_id": "rel-1"})
            )
            assert deleted == 1

            missing = await client.call_tool("recall", {"query": "x", "collection": "missing"})
            assert missing.is_error
            assert "not found" in missing.content[0].text.lower()

            down = await client.call_tool("recall", {"query": "x", "collection": "down"})
            assert down.is_error
            assert "reach" in down.content[0].text.lower()

            # Path-traversal collection names are rejected locally before any HTTP call.
            req_count = len(requests_log)
            traversal = await client.call_tool("recall", {"query": "x", "collection": "../escape"})
            assert traversal.is_error
            assert len(requests_log) == req_count

    asyncio.run(exercise())

    assert all(req[4] == "Bearer test-secret" for req in requests_log)
    assert requests_log[0][:4] == (
        "POST",
        "/v1/collections/team/memories",
        {"create": "true"},
        {
            "items": [
                {
                    "text": "Ship release on Friday",
                    "metadata": {"area": "ops"},
                    "document_id": "rel-1",
                }
            ],
            "chunk": True,
        },
    )
    assert requests_log[1][3] == {
        "query": "release Friday",
        "k": 3,
        "mode": "vector",
        "filter": {"area": "ops"},
    }
    assert requests_log[3][3] == {"ids": [], "filter": {"document_id": "rel-1"}}

    # Bad API key surfaces as ToolError.
    bad_auth = create_mcp_server(
        url="http://mw.test",
        api_key="wrong",
        transport=httpx.MockTransport(handler),
    )

    async def check_auth():
        async with Client(bad_auth) as client:
            res = await client.call_tool("list_collections", {})
            assert res.is_error
            assert "401" in res.content[0].text

    asyncio.run(check_auth())

    # Caller-owned MemwellClient is not closed by MCP server lifespan.
    if not use_fallback_httpx and importlib.util.find_spec("memwell_client"):
        from memwell_client import MemwellClient

        with MemwellClient(
            "http://mw.test", api_key="test-secret", transport=httpx.MockTransport(handler)
        ) as owned_by_caller:
            srv = create_mcp_server(client=owned_by_caller, default_collection="team")

            async def call_once():
                async with Client(srv) as c:
                    cols = _result_value(await c.call_tool("list_collections", {}))
                    assert cols[0]["name"] == "team"

            asyncio.run(call_once())
            assert not owned_by_caller._http.is_closed


def test_cli_mcp_dispatch_and_stdio_isolation(monkeypatch, tmp_path, capsys):
    """memwell mcp forwards --url / MEMWELL_URL / --collection / --data-dir and keeps stdout silent."""
    from memwell import cli
    from memwell import mcp as memwell_mcp

    calls: list[dict[str, Any]] = []

    class _FakeServer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self, transport: str = "stdio", **kwargs):
            calls.append({"create": self.kwargs, "transport": transport, "run_kwargs": kwargs})

    monkeypatch.setattr(memwell_mcp, "create_mcp_server", lambda **kw: _FakeServer(**kw))

    # 1. Explicit --url and --collection + MEMWELL_API_KEY.
    monkeypatch.setenv("MEMWELL_API_KEY", "k-env")
    monkeypatch.delenv("MEMWELL_URL", raising=False)
    cli.main(["mcp", "--url", "http://127.0.0.1:9000", "--collection", "work"])
    assert len(calls) == 1
    assert calls[0]["create"]["url"] == "http://127.0.0.1:9000"
    assert calls[0]["create"]["api_key"] == "k-env"
    assert calls[0]["create"]["default_collection"] == "work"
    assert calls[0]["transport"] == "stdio"

    # 2. MEMWELL_URL env var activates remote mode when --url is omitted.
    monkeypatch.setenv("MEMWELL_URL", "http://127.0.0.1:8123")
    cli.main(["mcp"])
    assert calls[-1]["create"]["url"] == "http://127.0.0.1:8123"
    assert calls[-1]["create"]["default_collection"] == "default"

    # 3. Local mode with --data-dir overrides ambient MEMWELL_URL.
    monkeypatch.setenv("MEMWELL_URL", "http://127.0.0.1:8123")
    cli.main(["mcp", "--data-dir", str(tmp_path), "--collection", "local"])
    assert calls[-1]["create"]["url"] is None
    assert calls[-1]["create"]["settings"].data_dir == str(tmp_path)
    assert calls[-1]["create"]["default_collection"] == "local"

    # 4. Combining --url and --data-dir fails with usage error (exit 2).
    with pytest.raises(SystemExit) as err:
        cli.main(["mcp", "--url", "http://127.0.0.1:8000", "--data-dir", str(tmp_path)])
    assert err.value.code == 2

    # Nothing written to stdout during CLI startup.
    assert capsys.readouterr().out == ""

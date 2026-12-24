"""MCP server exposing a memwell store or remote memwell server over stdio.

Requires the optional ``mcp`` extra (Python >= 3.11)::

    pip install ".[mcp]"
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx

from memwell import __version__
from memwell.config import Settings
from memwell.embeddings import Embedder, make_embedder
from memwell.store import NAME_RE, MemwellError, Store

try:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:
    raise ImportError(
        "memwell.mcp requires the optional 'mcp' extra (Python >= 3.11). "
        "Install it with: pip install 'memwell[mcp]'"
    ) from exc

__all__ = ["create_mcp_server"]

SearchMode = Literal["hybrid", "vector", "keyword"]


def _recall_item(hit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": int(hit["id"]),
        "text": str(hit["text"]),
        "metadata": dict(hit.get("metadata") or {}),
        "score": float(hit["score"]),
    }


def _memory_item(
    text: str, metadata: dict[str, Any] | None, document_id: str | None
) -> dict[str, Any]:
    item: dict[str, Any] = {"text": text, "metadata": dict(metadata) if metadata else {}}
    if document_id is not None:
        item["document_id"] = document_id
    return item


class _RemoteAPIError(Exception):
    def __init__(self, status_code: int, detail: object) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"memwell API error {status_code}: {detail}")


class _HttpxRemoteClient:
    """Minimal httpx fallback implementing the four endpoints used by memwell mcp."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise _RemoteAPIError(response.status_code, detail)
        return response.json()

    def list_collections(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/collections")["collections"]

    def add(
        self,
        collection: str,
        items: list[dict[str, Any]],
        *,
        chunk: bool = True,
        create: bool = False,
    ) -> list[dict[str, Any]]:
        params = {"create": "true"} if create else {}
        body = {"items": items, "chunk": chunk}
        return self._request(
            "POST", f"/v1/collections/{collection}/memories", json=body, params=params
        )["memories"]

    def search(
        self,
        collection: str,
        query: str,
        *,
        k: int = 10,
        mode: SearchMode = "hybrid",
        filter: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        body = {"query": query, "k": k, "mode": mode, "filter": dict(filter or {})}
        return self._request("POST", f"/v1/collections/{collection}/search", json=body)["results"]

    def delete(
        self,
        collection: str,
        *,
        ids: list[int] | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> int:
        body = {"ids": list(ids or ()), "filter": dict(filter or {})}
        return int(
            self._request("POST", f"/v1/collections/{collection}/delete", json=body)["deleted"]
        )

    def close(self) -> None:
        self._http.close()


def _make_remote_client(
    url: str,
    api_key: str | None,
    transport: httpx.BaseTransport | None,
) -> tuple[Any, type[Exception]]:
    try:
        from memwell_client import MemwellAPIError, MemwellClient
    except ImportError:
        return (
            _HttpxRemoteClient(url, api_key=api_key, transport=transport),
            _RemoteAPIError,
        )
    return (
        MemwellClient(base_url=url, api_key=api_key, transport=transport),
        MemwellAPIError,
    )


class _LocalBackend:
    def __init__(
        self,
        *,
        store: Store | None,
        settings: Settings,
        embedder: Embedder | None,
    ) -> None:
        self._provided_store = store
        self._settings = settings
        self._embedder = embedder
        self._store: Store | None = store

    def open(self) -> None:
        if self._store is None:
            self._store = Store(
                self._settings.data_dir,
                self._embedder or make_embedder(self._settings),
            )

    def close(self) -> None:
        if self._provided_store is None and self._store is not None:
            self._store.close()
            self._store = None

    def _active(self) -> Store:
        if self._store is None:
            self.open()
        assert self._store is not None
        return self._store

    def remember(
        self,
        text: str,
        collection: str,
        metadata: dict[str, Any] | None,
        document_id: str | None,
    ) -> list[int]:
        try:
            col = self._active().get_or_create(collection)
            memories = col.add(
                [_memory_item(text, metadata, document_id)],
                chunk=True,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            return [m.id for m in memories]
        except MemwellError as exc:
            raise ToolError(str(exc)) from exc

    def recall(
        self,
        query: str,
        collection: str,
        k: int,
        mode: SearchMode,
        filter: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        try:
            hits = self._active().get(collection).search(query, k=k, mode=mode, filters=filter)
            return [_recall_item(hit) for hit in hits]
        except MemwellError as exc:
            raise ToolError(str(exc)) from exc

    def forget(
        self,
        collection: str,
        ids: list[int] | None,
        document_id: str | None,
    ) -> int:
        filters = {"document_id": document_id} if document_id is not None else None
        try:
            return self._active().get(collection).delete(ids=ids, filters=filters)
        except MemwellError as exc:
            raise ToolError(str(exc)) from exc

    def list_collections(self) -> list[dict[str, Any]]:
        try:
            return self._active().list_info()
        except MemwellError as exc:
            raise ToolError(str(exc)) from exc


class _RemoteBackend:
    def __init__(
        self,
        *,
        url: str | None,
        api_key: str | None,
        client: Any | None,
        transport: httpx.BaseTransport | None,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._transport = transport
        self._provided_client = client
        self._client: Any | None = client
        self._api_error: tuple[type[Exception], ...] = (_RemoteAPIError,)
        if client is not None:
            try:
                from memwell_client import MemwellAPIError

                self._api_error = (_RemoteAPIError, MemwellAPIError)
            except ImportError:
                pass

    def open(self) -> None:
        if self._client is None:
            assert self._url is not None
            client, err_cls = _make_remote_client(self._url, self._api_key, self._transport)
            self._client = client
            self._api_error = (_RemoteAPIError, err_cls)

    def close(self) -> None:
        if self._provided_client is None and self._client is not None:
            self._client.close()
            self._client = None

    def _active(self) -> Any:
        if self._client is None:
            self.open()
        return self._client

    def _call(self, fn: Any) -> Any:
        try:
            return fn()
        except self._api_error as exc:
            raise ToolError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"Could not reach memwell server: {exc}") from exc

    def remember(
        self,
        text: str,
        collection: str,
        metadata: dict[str, Any] | None,
        document_id: str | None,
    ) -> list[int]:
        if not NAME_RE.fullmatch(collection):
            raise ToolError(
                "Collection names use letters, digits, '-' and '_' (max 64, no leading symbol)"
            )
        client = self._active()
        item = _memory_item(text, metadata, document_id)
        memories = self._call(lambda: client.add(collection, [item], chunk=True, create=True))
        return [int(m["id"]) for m in memories]

    def recall(
        self,
        query: str,
        collection: str,
        k: int,
        mode: SearchMode,
        filter: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if not NAME_RE.fullmatch(collection):
            raise ToolError(f"Collection {collection!r} not found")
        client = self._active()
        hits = self._call(lambda: client.search(collection, query, k=k, mode=mode, filter=filter))
        return [_recall_item(hit) for hit in hits]

    def forget(
        self,
        collection: str,
        ids: list[int] | None,
        document_id: str | None,
    ) -> int:
        if not NAME_RE.fullmatch(collection):
            raise ToolError(f"Collection {collection!r} not found")
        client = self._active()
        flt = {"document_id": document_id} if document_id is not None else None
        return int(self._call(lambda: client.delete(collection, ids=ids or (), filter=flt)))

    def list_collections(self) -> list[dict[str, Any]]:
        client = self._active()
        return list(self._call(client.list_collections))


def create_mcp_server(
    *,
    store: Store | None = None,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    url: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    transport: httpx.BaseTransport | None = None,
    default_collection: str = "default",
) -> MCPServer:
    """Build a memwell :class:`~mcp.server.MCPServer`.

    By default opens ``MEMWELL_DATA_DIR`` in-process via :class:`~memwell.store.Store`.
    Pass ``url`` (or ``client``) to talk to a running memwell HTTP server instead.
    """
    if not isinstance(default_collection, str) or not NAME_RE.fullmatch(default_collection):
        raise ValueError(
            f"Invalid default collection {default_collection!r}: "
            "use letters, digits, '-' and '_' (max 64, no leading symbol)."
        )

    is_remote = url is not None or client is not None
    if store is not None and is_remote:
        raise ValueError("Pass either a local store or a remote url/client, not both.")

    if is_remote:
        resolved_key = (
            api_key if api_key is not None else (os.environ.get("MEMWELL_API_KEY") or None)
        )
        backend: _LocalBackend | _RemoteBackend = _RemoteBackend(
            url=url,
            api_key=resolved_key,
            client=client,
            transport=transport,
        )
    else:
        resolved_settings = settings or Settings.from_env()
        backend = _LocalBackend(store=store, settings=resolved_settings, embedder=embedder)

    @asynccontextmanager
    async def lifespan(_: MCPServer) -> AsyncIterator[None]:
        backend.open()
        try:
            yield
        finally:
            backend.close()

    server = MCPServer(
        name="memwell",
        version=__version__,
        instructions=(
            "Long-term memory backed by memwell. Use remember to store text, "
            "recall to search by meaning and keywords, forget to delete memories, "
            "and list_collections to inspect available collections."
        ),
        lifespan=lifespan,
        log_level="WARNING",
    )

    write_annotations = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=is_remote,
    )
    read_annotations = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=is_remote,
    )
    delete_annotations = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=is_remote,
    )

    @server.tool(annotations=write_annotations)
    def remember(
        text: str,
        collection: str = default_collection,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
    ) -> list[int]:
        """Store a memory (chunked if long) in a memwell collection and return the new IDs."""
        if not text.strip():
            raise ToolError("text must not be empty")
        return backend.remember(text, collection, metadata, document_id)

    @server.tool(annotations=read_annotations)
    def recall(
        query: str,
        collection: str = default_collection,
        k: int = 5,
        mode: SearchMode = "hybrid",
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search a memwell collection and return matching memories (id, text, metadata, score)."""
        if k < 1 or k > 1000:
            raise ToolError("k must be between 1 and 1000")
        if not query.strip():
            raise ToolError("query must not be empty")
        return backend.recall(query, collection, k, mode, filter)

    @server.tool(annotations=delete_annotations)
    def forget(
        collection: str,
        ids: list[int] | None = None,
        document_id: str | None = None,
    ) -> int:
        """Delete memories from a collection by IDs or by document_id. Choose one selector."""
        if document_id is not None and not document_id.strip():
            raise ToolError("document_id must not be blank.")
        if not ids and not document_id:
            raise ToolError("Provide ids or document_id to forget.")
        if ids and document_id:
            raise ToolError("Choose either ids or document_id, not both.")
        return backend.forget(collection, ids, document_id)

    @server.tool(annotations=read_annotations)
    def list_collections() -> list[dict[str, Any]]:
        """List available memwell collections and their metadata."""
        return backend.list_collections()

    return server

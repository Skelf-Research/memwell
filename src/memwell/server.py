"""HTTP API (FastAPI). Run with ``memwell serve`` or ``uvicorn memwell.server:app``."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from memwell import __version__
from memwell.config import Settings
from memwell.embeddings import Embedder, make_embedder
from memwell.store import MemwellError, Store

MAX_MEMORY_ID = 2**63 - 1
MemoryIdPath = Annotated[int, Path(ge=1, le=MAX_MEMORY_ID)]


class CollectionCreate(BaseModel):
    name: str
    description: str = ""


class MemoryIn(BaseModel):
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    document_id: str | None = None


class AddRequest(BaseModel):
    items: list[MemoryIn] = Field(min_length=1, max_length=1000)
    chunk: bool = True


class SearchRequest(BaseModel):
    query: str
    k: int = Field(10, ge=1, le=1000)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    filter: dict[str, Any] = Field(default_factory=dict)
    min_score: float | None = Field(default=None, ge=-1, le=1)


class MetadataUpdate(BaseModel):
    metadata: dict[str, Any]
    replace: bool = False


class DeleteRequest(BaseModel):
    ids: list[Annotated[int, Field(ge=1, le=MAX_MEMORY_ID)]] = Field(default_factory=list)
    filter: dict[str, Any] = Field(default_factory=dict)


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = Store(settings.data_dir, embedder or make_embedder(settings))
        yield
        app.state.store.close()

    app = FastAPI(title="memwell", version=__version__, lifespan=lifespan)

    @app.exception_handler(MemwellError)
    async def _memwell_error(_: Request, exc: MemwellError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    def auth(request: Request) -> None:
        if not settings.api_key:
            return
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(token.encode(), settings.api_key.encode()):
            raise HTTPException(status_code=401, detail="Missing or invalid API key")

    def store(request: Request) -> Store:
        return request.app.state.store

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "embedder": request.app.state.store.embedder.name,
        }

    deps = [Depends(auth)]

    @app.get("/v1/collections", dependencies=deps)
    def list_collections(s: Store = Depends(store)) -> dict[str, Any]:
        return {"collections": s.list_info()}

    @app.post("/v1/collections", status_code=201, dependencies=deps)
    def create_collection(body: CollectionCreate, s: Store = Depends(store)) -> dict[str, Any]:
        return s.create(body.name, body.description).info()

    @app.get("/v1/collections/{name}", dependencies=deps)
    def get_collection(name: str, s: Store = Depends(store)) -> dict[str, Any]:
        return s.get(name).info()

    @app.delete("/v1/collections/{name}", dependencies=deps)
    def delete_collection(name: str, s: Store = Depends(store)) -> dict[str, Any]:
        s.delete(name)
        return {"deleted": name}

    @app.post("/v1/collections/{name}/memories", status_code=201, dependencies=deps)
    def add_memories(
        name: str,
        body: AddRequest,
        create: bool = Query(False, description="Create the collection if it does not exist"),
        s: Store = Depends(store),
    ) -> dict[str, Any]:
        collection = s.get_or_create(name) if create else s.get(name)
        memories = collection.add(
            [item.model_dump() for item in body.items],
            chunk=body.chunk,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        return {"memories": [m.to_dict() for m in memories]}

    @app.get("/v1/collections/{name}/memories", dependencies=deps)
    def list_memories(
        name: str,
        limit: int = Query(50, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        document_id: str | None = None,
        s: Store = Depends(store),
    ) -> dict[str, Any]:
        filters = {"document_id": document_id} if document_id is not None else None
        memories, total = s.get(name).list(limit=limit, offset=offset, filters=filters)
        return {"memories": [m.to_dict() for m in memories], "total": total}

    @app.get("/v1/collections/{name}/memories/{memory_id}", dependencies=deps)
    def get_memory(name: str, memory_id: MemoryIdPath, s: Store = Depends(store)) -> dict[str, Any]:
        return s.get(name).get(memory_id).to_dict()

    @app.patch("/v1/collections/{name}/memories/{memory_id}", dependencies=deps)
    def update_memory(
        name: str, memory_id: MemoryIdPath, body: MetadataUpdate, s: Store = Depends(store)
    ) -> dict[str, Any]:
        return s.get(name).update_metadata(memory_id, body.metadata, body.replace).to_dict()

    @app.delete("/v1/collections/{name}/memories/{memory_id}", dependencies=deps)
    def delete_memory(
        name: str, memory_id: MemoryIdPath, s: Store = Depends(store)
    ) -> dict[str, Any]:
        collection = s.get(name)
        collection.get(memory_id)  # 404 if missing
        return {"deleted": collection.delete(ids=[memory_id])}

    @app.post("/v1/collections/{name}/delete", dependencies=deps)
    def delete_many(name: str, body: DeleteRequest, s: Store = Depends(store)) -> dict[str, Any]:
        return {"deleted": s.get(name).delete(ids=body.ids, filters=body.filter)}

    @app.post("/v1/collections/{name}/search", dependencies=deps)
    def search(name: str, body: SearchRequest, s: Store = Depends(store)) -> dict[str, Any]:
        results = s.get(name).search(
            body.query, k=body.k, mode=body.mode, filters=body.filter, min_score=body.min_score
        )
        return {"results": results, "mode": body.mode}

    return app


def __getattr__(name: str) -> Any:
    # Lazily build ``app`` so ``uvicorn memwell.server:app`` works without import-time side effects.
    if name == "app":
        return create_app()
    raise AttributeError(name)

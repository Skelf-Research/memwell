import json

import httpx
import pytest
from fastapi.testclient import TestClient

from memwell.config import Settings
from memwell.embeddings import HashEmbedder, OpenAICompatibleEmbedder
from memwell.server import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(data_dir=str(tmp_path)), embedder=HashEmbedder(128))
    with TestClient(app) as c:
        yield c


def test_full_flow(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/v1/collections", json={"name": "agent"}).status_code == 201
    assert client.post("/v1/collections", json={"name": "agent"}).status_code == 409

    r = client.post(
        "/v1/collections/agent/memories",
        json={
            "items": [
                {"text": "The user's name is Priya", "metadata": {"kind": "profile"}},
                {"text": "Priya is planning a trip to Lisbon in May", "document_id": "chat-1"},
            ]
        },
    )
    assert r.status_code == 201
    ids = [m["id"] for m in r.json()["memories"]]

    r = client.post("/v1/collections/agent/search", json={"query": "where is the trip", "k": 1})
    assert r.status_code == 200
    assert "Lisbon" in r.json()["results"][0]["text"]

    assert client.get("/v1/collections/agent").json()["count"] == 2
    listing = client.get("/v1/collections/agent/memories", params={"document_id": "chat-1"}).json()
    assert listing["total"] == 1

    r = client.patch(f"/v1/collections/agent/memories/{ids[0]}", json={"metadata": {"v": 2}})
    assert r.json()["metadata"] == {"kind": "profile", "v": 2}

    assert client.delete(f"/v1/collections/agent/memories/{ids[0]}").json() == {"deleted": 1}
    assert client.get(f"/v1/collections/agent/memories/{ids[0]}").status_code == 404
    r = client.post("/v1/collections/agent/delete", json={"filter": {"document_id": "chat-1"}})
    assert r.json() == {"deleted": 1}

    assert client.delete("/v1/collections/agent").status_code == 200
    assert client.get("/v1/collections").json() == {"collections": []}


def test_list_collections_includes_incompatible_embedder(tmp_path):
    settings = Settings(data_dir=str(tmp_path))
    with TestClient(create_app(settings, embedder=HashEmbedder(128))) as first:
        legacy = first.post("/v1/collections", json={"name": "old", "description": "Earlier data"})
        assert legacy.status_code == 201

    with TestClient(create_app(settings, embedder=HashEmbedder(64))) as second:
        active = second.post("/v1/collections", json={"name": "active"})
        response = second.get("/v1/collections")
        assert response.status_code == 200
        assert response.json()["collections"] == [
            active.json(),
            {**legacy.json(), "count": None, "usable": False},
        ]
        assert second.get("/v1/collections/old").status_code == 409


def test_list_memories_pagination(client):
    path = "/v1/collections/paging/memories"
    items = [
        {"text": f"Memory {i}", "document_id": "odd" if i % 2 else "even"} for i in range(1, 8)
    ]
    assert client.post(path, params={"create": "true"}, json={"items": items}).status_code == 201

    for params, ids, total in (
        ({"limit": 3}, [1, 2, 3], 7),
        ({"limit": 3, "offset": 3}, [4, 5, 6], 7),
        ({"offset": 6}, [7], 7),
        ({"offset": 50}, [], 7),
        ({"document_id": "odd", "limit": 2}, [1, 3], 4),
        ({"document_id": "odd", "limit": 2, "offset": 2}, [5, 7], 4),
    ):
        response = client.get(path, params=params)
        assert response.status_code == 200, params
        page = response.json()
        assert [memory["id"] for memory in page["memories"]] == ids, params
        assert page["total"] == total, params

    for params in ({"limit": 0}, {"limit": 1001}, {"offset": -1}):
        assert client.get(path, params=params).status_code == 422, params


def test_add_with_create_flag(client):
    r = client.post("/v1/collections/new/memories?create=true", json={"items": [{"text": "hi"}]})
    assert r.status_code == 201
    assert (
        client.post("/v1/collections/missing/memories", json={"items": [{"text": "x"}]}).status_code
        == 404
    )


def test_search_accepts_minimum_vector_score(client):
    response = client.post(
        "/v1/collections/notes/memories?create=true",
        json={"items": [{"text": "tea"}, {"text": "volcano"}]},
    )
    assert response.status_code == 201
    path = "/v1/collections/notes/search"
    query = {"query": "tea", "mode": "vector"}
    assert len(client.post(path, json=query).json()["results"]) == 2

    response = client.post(path, json={**query, "min_score": 0.9})
    assert response.status_code == 200
    assert [hit["text"] for hit in response.json()["results"]] == ["tea"]
    assert client.post(path, json={**query, "min_score": 1.1}).status_code == 422


def test_validation_errors(client):
    client.post("/v1/collections", json={"name": "c"})
    assert client.post("/v1/collections/c/memories", json={"items": []}).status_code == 422
    assert (
        client.post("/v1/collections/c/search", json={"query": "x", "mode": "nope"}).status_code
        == 422
    )
    assert client.post("/v1/collections", json={"name": "bad name"}).status_code == 400


def test_invalid_collection_name_lookup_is_not_found(client):
    assert client.get("/v1/collections/bad%20name").status_code == 404
    assert client.delete("/v1/collections/bad%20name").status_code == 404


@pytest.mark.parametrize("memory_id", [0, -1, 2**63])
def test_out_of_range_memory_ids_are_rejected(client, memory_id):
    base_path = "/v1/collections/c"
    assert client.post("/v1/collections", json={"name": "c"}).status_code == 201

    path = f"{base_path}/memories/{memory_id}"
    assert client.get(path).status_code == 422
    assert client.patch(path, json={"metadata": {}}).status_code == 422
    assert client.delete(path).status_code == 422
    assert client.post(f"{base_path}/delete", json={"ids": [memory_id]}).status_code == 422


def test_largest_memory_id_is_accepted(client):
    assert client.post("/v1/collections", json={"name": "c"}).status_code == 201
    memory_id = 2**63 - 1

    assert client.get(f"/v1/collections/c/memories/{memory_id}").status_code == 404
    response = client.post("/v1/collections/c/delete", json={"ids": [memory_id]})
    assert response.status_code == 200
    assert response.json() == {"deleted": 0}


def test_api_key(tmp_path):
    app = create_app(Settings(data_dir=str(tmp_path), api_key="s3cret"), embedder=HashEmbedder(32))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/v1/collections").status_code == 401
        assert (
            c.get("/v1/collections", headers={"Authorization": "Bearer wrong"}).status_code == 401
        )
        ok = c.get("/v1/collections", headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200


def test_all_v1_routes_require_api_key(tmp_path):
    app = create_app(Settings(data_dir=str(tmp_path), api_key="s3cret"), embedder=HashEmbedder(32))
    checked = 0
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        for route in app.routes:
            if not route.path.startswith("/v1/"):
                continue
            path = route.path.format(name="c", memory_id=1)
            for method in sorted(route.methods):
                response = c.request(method, path, json={})
                assert response.status_code == 401, (
                    f"{method} {route.path} returned {response.status_code}"
                )
                checked += 1
        assert checked > 0
        assert (
            c.get("/v1/collections", headers={"Authorization": "bearer s3cret"}).status_code == 200
        )


def test_reserved_metadata_returns_bad_request(client):
    client.post("/v1/collections", json={"name": "c"})
    response = client.post(
        "/v1/collections/c/memories",
        json={"items": [{"text": "hello", "metadata": {"document_id": "d"}}]},
    )
    assert response.status_code == 400
    assert "'document_id' is reserved" in response.json()["detail"]
    memory = client.post(
        "/v1/collections/c/memories",
        json={"items": [{"text": "hello", "document_id": "d", "metadata": {"tag": "ok"}}]},
    ).json()["memories"][0]
    for replace in (False, True):
        response = client.patch(
            f"/v1/collections/c/memories/{memory['id']}",
            json={"metadata": {"document_id": "other"}, "replace": replace},
        )
        assert response.status_code == 400
        assert "'document_id' is reserved" in response.json()["detail"]
    saved = client.get(f"/v1/collections/c/memories/{memory['id']}").json()
    assert saved["metadata"] == {"tag": "ok"}
    assert saved["document_id"] == "d"


def _embedding_app(tmp_path, handler, api_key="sk-secret-key"):
    embedder = OpenAICompatibleEmbedder(
        model="test-embed",
        base_url="http://embed.local/v1",
        api_key=api_key,
        transport=httpx.MockTransport(handler),
    )
    return create_app(Settings(data_dir=str(tmp_path)), embedder=embedder)


def test_embedding_api_error_returns_502(tmp_path):
    state = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["fail"]:
            return httpx.Response(503, json={"error": "overloaded"})
        n = len(json.loads(request.content)["input"])
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": [1.0, 0.0, 0.5]} for i in range(n)]}
        )

    with TestClient(_embedding_app(tmp_path, handler)) as client:
        assert client.post("/v1/collections", json={"name": "b"}).status_code == 201
        assert (
            client.post("/v1/collections/b/memories", json={"items": [{"text": "x"}]}).status_code
            == 201
        )

        state["fail"] = True
        for path, body in [
            ("/v1/collections/b/search", {"query": "x"}),
            ("/v1/collections/b/memories", {"items": [{"text": "y"}]}),
        ]:
            r = client.post(path, json=body)
            assert r.status_code == 502
            detail = r.json()["detail"]
            assert detail == "Embedding request failed: 503 from http://embed.local/v1/embeddings"
            assert "sk-secret-key" not in detail


def test_unreachable_embedding_api_returns_502(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with TestClient(_embedding_app(tmp_path, handler)) as client:
        r = client.post("/v1/collections", json={"name": "b"})
        assert r.status_code == 502
        detail = r.json()["detail"]
        assert detail.startswith("Could not reach the embeddings API at http://embed.local/v1: ")
        assert "connection refused" in detail
        assert "sk-secret-key" not in detail

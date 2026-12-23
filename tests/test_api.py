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


def test_add_with_create_flag(client):
    r = client.post("/v1/collections/new/memories?create=true", json={"items": [{"text": "hi"}]})
    assert r.status_code == 201
    assert (
        client.post("/v1/collections/missing/memories", json={"items": [{"text": "x"}]}).status_code
        == 404
    )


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

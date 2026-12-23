import pytest
from fastapi.testclient import TestClient

from memwell.config import Settings
from memwell.embeddings import HashEmbedder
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

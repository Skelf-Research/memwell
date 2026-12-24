import json

import httpx
import numpy as np
import pytest

from memwell.config import Settings
from memwell.embeddings import HashEmbedder, OpenAICompatibleEmbedder, make_embedder


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(64)
    a = e.embed(["the cat sat on the mat", "the cat sat on the mat"])
    assert a.shape == (2, 64)
    assert np.allclose(a[0], a[1])
    assert abs(np.linalg.norm(a[0]) - 1.0) < 1e-5


def test_hash_embedder_similarity_tracks_word_overlap():
    e = HashEmbedder(256)
    q, near, far = e.embed(["coffee brewing tips", "tips for brewing coffee", "tax law in Spain"])
    assert float(q @ near) > float(q @ far)


def test_openai_compatible_embedder_uses_endpoint():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        body = request.read()
        import json

        inputs = json.loads(body)["input"]
        data = [{"index": i, "embedding": [float(i), 1.0, 0.0]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data})

    e = OpenAICompatibleEmbedder(
        model="m",
        base_url="http://embed.test/v1",
        api_key="k",
        transport=httpx.MockTransport(handler),
    )
    out = e.embed(["a", "b"])
    assert out.shape == (2, 3)
    assert e.dimensions == 3
    assert seen == {"path": "/v1/embeddings", "auth": "Bearer k"}


def test_make_embedder_default_is_hash():
    assert make_embedder(Settings()).name == "hash-384"


@pytest.mark.parametrize("counts", [(1,), (0,), (3,), (1, 3)])
def test_embedding_count_must_match_each_batch(counts):
    responses = iter(counts)

    def handler(request):
        count = next(responses)
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(count)]},
        )

    embedder = OpenAICompatibleEmbedder(
        model="test",
        base_url="http://embed.test/v1",
        batch_size=2,
        transport=httpx.MockTransport(handler),
    )
    # In the last case, 1 + 3 equals the total input count, but each batch is wrong.
    with pytest.raises(ValueError, match=f"returned {counts[0]} vectors for 2 inputs"):
        embedder.embed(["text"] * (2 * len(counts)))
    assert embedder._dimensions is None


def test_embedding_batches_preserve_response_order():
    sizes = []

    def handler(request):
        inputs = json.loads(request.content)["input"]
        sizes.append(len(inputs))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(text), 1.0]}
                    for i, text in reversed(list(enumerate(inputs)))
                ]
            },
        )

    embedder = OpenAICompatibleEmbedder(
        model="test",
        base_url="http://embed.test/v1",
        batch_size=2,
        transport=httpx.MockTransport(handler),
    )
    out = embedder.embed(["1", "2", "3"])
    assert sizes == [2, 1]
    assert out.tolist() == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]

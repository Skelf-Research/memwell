import math

import numpy as np
import pytest

from memwell.embeddings import HashEmbedder
from memwell.store import Conflict, MemwellError, NotFound, Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path, HashEmbedder(128))
    yield s
    s.close()


def seed(collection):
    return collection.add(
        [
            {"text": "Alice prefers green tea in the morning", "metadata": {"user": "alice"}},
            {"text": "Bob drinks black coffee every day", "metadata": {"user": "bob"}},
            {
                "text": "Alice is allergic to peanuts",
                "metadata": {"user": "alice"},
                "document_id": "health",
            },
        ]
    )


def test_create_retries_after_dimensions_failure(tmp_path):
    class FlakyEmbedder(HashEmbedder):
        failed = False

        @property
        def dimensions(self):
            if not self.failed:
                self.failed = True
                raise RuntimeError("embedder unavailable")
            return super().dimensions

    store = Store(tmp_path, FlakyEmbedder())
    try:
        with pytest.raises(RuntimeError, match="embedder unavailable"):
            store.create("a")
        assert store.list() == []
        assert not (store.root / "a").exists()
        assert store.create("a").name == "a"
    finally:
        store.close()


def test_create_recovers_empty_directory(store):
    (store.root / "a").mkdir()
    assert store.create("a").name == "a"
    assert store.list() == ["a"]


def test_create_preserves_orphaned_data(store):
    path = store.root / "a"
    path.mkdir()
    (path / "memories.db").write_bytes(b"old data")
    assert store.create("a").name == "a"
    assert store.list() == ["a"]
    (backup,) = store.root.glob(".orphan-a-*")
    assert (backup / "memories.db").read_bytes() == b"old data"


def test_create_rolls_back_failed_initialization(store, monkeypatch):
    def fail(*args):
        raise RuntimeError("initialization failed")

    with monkeypatch.context() as patch:
        patch.setattr("memwell.store.Collection", fail)
        with pytest.raises(RuntimeError, match="initialization failed"):
            store.create("a")
    assert not (store.root / "a").exists()
    assert store.create("a").name == "a"


def test_create_list_delete_collection(store):
    store.create("notes", "my notes")
    assert store.list() == ["notes"]
    assert store.get("notes").info()["description"] == "my notes"
    with pytest.raises(Conflict):
        store.create("notes")
    store.delete("notes")
    assert store.list() == []
    with pytest.raises(NotFound):
        store.get("notes")


def test_invalid_collection_name(store):
    with pytest.raises(MemwellError):
        store.create("../escape")


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_search_modes_find_the_right_memory(store, mode):
    c = store.create("m")
    seed(c)
    results = c.search("what does alice drink? tea", k=2, mode=mode)
    assert results
    assert "tea" in results[0]["text"]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_zero_query_vector_does_not_match_memories(store, mode):
    collection = store.create("m")
    collection.add([{"text": "hello world"}, {"text": "🙂🙂"}])

    assert collection.search("???", mode=mode) == []


def test_hybrid_uses_keyword_hits_when_query_vector_is_zero(store, monkeypatch):
    collection = store.create("m")
    collection.add([{"text": "hello world"}, {"text": "other memory"}])
    monkeypatch.setattr(
        collection.embedder,
        "embed",
        lambda texts: np.zeros((len(texts), collection.embedder.dimensions), dtype=np.float32),
    )

    results = collection.search("hello", mode="hybrid")
    assert [hit["text"] for hit in results] == ["hello world"]
    assert set(results[0]["scores"]) == {"keyword"}


def test_search_minimum_vector_score_keeps_keyword_matches_in_hybrid(store):
    collection = store.create("minimum-score")
    exact, keyword, unrelated = collection.add(
        [{"text": "tea"}, {"text": "tea orchard ginger citrus pear tonic"}, {"text": "volcano"}]
    )

    unfiltered = collection.search("tea", mode="vector")
    assert {hit["id"] for hit in unfiltered} == {exact.id, keyword.id, unrelated.id}

    vector = collection.search("tea", mode="vector", min_score=0.9)
    assert [hit["id"] for hit in vector] == [exact.id]

    hybrid = collection.search("tea", mode="hybrid", min_score=0.9)
    assert {hit["id"] for hit in hybrid} == {exact.id, keyword.id}
    keyword_hit = next(hit for hit in hybrid if hit["id"] == keyword.id)
    assert keyword_hit["scores"]["vector"] < 0.9
    assert "keyword" in keyword_hit["scores"]
    assert collection.search("tea", mode="keyword", min_score=0.9) == collection.search(
        "tea", mode="keyword"
    )


def test_filters(store):
    c = store.create("m")
    seed(c)
    results = c.search("drink", k=5, mode="vector", filters={"user": "bob"})
    assert [r["metadata"]["user"] for r in results] == ["bob"]
    results = c.search("alice", k=5, mode="keyword", filters={"document_id": "health"})
    assert len(results) == 1 and "peanuts" in results[0]["text"]
    with pytest.raises(MemwellError):
        c.search("x", filters={"bad key!": 1})


@pytest.mark.parametrize(("flag", "number"), [(True, 1), (False, 0)])
def test_boolean_filters_do_not_match_numbers(store, flag, number):
    c = store.create("m")
    c.add(
        [
            {"text": "flag", "metadata": {"value": flag}},
            {"text": "number", "metadata": {"value": number}},
        ]
    )
    rows, total = c.list(filters={"value": number})
    assert total == 1
    assert rows[0].text == "number"
    assert c.delete(filters={"value": flag}) == 1
    assert [row.text for row in c.list()[0]] == ["number"]


@pytest.mark.parametrize(("value", "text"), [([1, 2], "[1,2]"), ({"id": 1}, '{"id":1}')])
def test_string_filter_does_not_delete_json_containers(store, value, text):
    c = store.create("m")
    c.add(
        [
            {"text": "container", "metadata": {"value": value}},
            {"text": "string", "metadata": {"value": text}},
        ]
    )
    assert c.delete(filters={"value": text}) == 1
    assert [row.text for row in c.list()[0]] == ["container"]


def test_delete_and_persistence(tmp_path):
    s = Store(tmp_path, HashEmbedder(128))
    c = s.create("m")
    added = seed(c)
    assert c.delete(filters={"document_id": "health"}) == 1
    assert c.delete(ids=[added[0].id]) == 1
    s.close()

    reopened = Store(tmp_path, HashEmbedder(128)).get("m")
    memories, total = reopened.list()
    assert total == 1
    assert memories[0].text.startswith("Bob")
    assert [r["text"] for r in reopened.search("coffee", mode="vector")][0].startswith("Bob")
    with pytest.raises(NotFound):
        reopened.get(added[0].id)


def test_update_metadata(store):
    c = store.create("m")
    m = seed(c)[0]
    assert c.update_metadata(m.id, {"pinned": True}).metadata == {"user": "alice", "pinned": True}
    assert c.update_metadata(m.id, {"x": 1}, replace=True).metadata == {"x": 1}


def test_chunking_on_add(store):
    c = store.create("m")
    long_text = " ".join(f"Fact {i} about the project." for i in range(300))
    memories = c.add([{"text": long_text, "document_id": "doc"}], chunk_size=300, chunk_overlap=30)
    assert len(memories) > 1
    assert {m.document_id for m in memories} == {"doc"}
    assert [m.chunk_index for m in memories] == list(range(len(memories)))


def test_embedder_mismatch_is_refused(tmp_path):
    Store(tmp_path, HashEmbedder(128)).create("m")
    with pytest.raises(Conflict):
        Store(tmp_path, HashEmbedder(64)).get("m")


class _CosineEmbedder:
    """Deterministic 2D embedder mapping 'cos:<value>' to unit vector (value, sqrt(1-value^2))."""

    name = "test-cosine-2"

    @property
    def dimensions(self) -> int:
        return 2

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            x = float(text.split("cos:", 1)[1].split()[0])
            rows.append([x, math.sqrt(max(0.0, 1.0 - x * x))])
        return np.asarray(rows, dtype=np.float32)


def test_selective_filter_vector_search_returns_all_matches(store):
    c = store.create("selective")
    distractors = [
        {"text": f"deployment checklist rollout item {i}", "metadata": {"tag": "common"}}
        for i in range(120)
    ]
    targets = [
        {"text": f"quiet archive note {label}", "metadata": {"tag": "rare"}}
        for label in ("amber", "birch", "cedar", "dune")
    ]
    c.add(distractors)
    added_targets = c.add(targets)
    target_ids = {m.id for m in added_targets}

    results = c.search("deployment checklist rollout", k=4, mode="vector", filters={"tag": "rare"})
    assert {r["id"] for r in results} == target_ids
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)

    # Fewer total matches than k: returns all existing matches without looping unboundedly.
    fewer = c.search("deployment checklist rollout", k=10, mode="vector", filters={"tag": "rare"})
    assert {r["id"] for r in fewer} == target_ids

    # Zero matching memories: returns empty list cleanly.
    assert (
        c.search("deployment checklist rollout", k=5, mode="vector", filters={"tag": "none"}) == []
    )


def test_selective_filter_preserves_vector_ranking_and_caps_at_k(tmp_path):
    s = Store(tmp_path, _CosineEmbedder())
    try:
        c = s.create("ranked")
        c.add(
            [
                {"text": f"cos:0.999 distractor {i}", "metadata": {"group": "noise"}}
                for i in range(120)
            ]
        )
        target_scores = [0.25, 0.85, 0.10, 0.70, 0.40, 0.55]
        added = c.add(
            [
                {"text": f"cos:{score} target", "metadata": {"group": "keep"}}
                for score in target_scores
            ]
        )
        expected_order = [m.id for _, m in sorted(zip(target_scores, added), reverse=True)]

        top3 = c.search("cos:1.0 query", k=3, mode="vector", filters={"group": "keep"})
        assert [r["id"] for r in top3] == expected_order[:3]

        all_six = c.search("cos:1.0 query", k=6, mode="vector", filters={"group": "keep"})
        assert [r["id"] for r in all_six] == expected_order

        bounded = c.search("cos:1.0 query", k=12, mode="vector", filters={"group": "keep"})
        assert [r["id"] for r in bounded] == expected_order
    finally:
        s.close()


def test_selective_filter_hybrid_search_recalls_vector_only_matches(store):
    c = store.create("hybrid")
    c.add(
        [
            {"text": f"telemetry pipeline alert {i}", "metadata": {"team": "other"}}
            for i in range(120)
        ]
    )
    targets = c.add(
        [
            {"text": f"botanical sketch entry {name}", "metadata": {"team": "target"}}
            for name in ("fern", "moss", "lichen")
        ]
    )
    results = c.search("telemetry pipeline alert", k=3, mode="hybrid", filters={"team": "target"})
    assert {r["id"] for r in results} == {m.id for m in targets}
    assert all("vector" in r["scores"] for r in results)


def test_filtered_vector_search_deleted_empty_and_boundary_counts(store):
    empty = store.create("empty")
    assert empty.search("anything", k=5, mode="vector", filters={"tag": "x"}) == []
    assert empty.search("anything", k=5, mode="hybrid", filters={"tag": "x"}) == []

    # total < k boundary
    small = store.create("small")
    small_added = small.add(
        [
            {"text": "alpha beta", "metadata": {"tag": "no"}},
            {"text": "gamma delta", "metadata": {"tag": "yes"}},
        ]
    )
    small_res = small.search("alpha beta", k=10, mode="vector", filters={"tag": "yes"})
    assert [r["id"] for r in small_res] == [small_added[1].id]

    # total == 10 * k boundary
    boundary = store.create("boundary")
    boundary.add([{"text": f"alpha beta {i}", "metadata": {"tag": "no"}} for i in range(28)])
    b_targets = boundary.add(
        [
            {"text": "gamma delta one", "metadata": {"tag": "yes"}},
            {"text": "epsilon zeta two", "metadata": {"tag": "yes"}},
        ]
    )
    b_res = boundary.search("alpha beta", k=3, mode="vector", filters={"tag": "yes"})
    assert {r["id"] for r in b_res} == {m.id for m in b_targets}

    # Deleted entries are never returned and do not prevent remaining matches from being recalled.
    c = store.create("deletes")
    distractors = c.add(
        [{"text": f"alpha beta {i}", "metadata": {"tag": "no"}} for i in range(100)]
    )
    targets = c.add([{"text": f"quiet note {i}", "metadata": {"tag": "yes"}} for i in range(5)])
    c.delete(ids=[targets[0].id, targets[1].id] + [m.id for m in distractors[:30]])
    surviving = {m.id for m in targets[2:]}

    after_delete = c.search("alpha beta", k=5, mode="vector", filters={"tag": "yes"})
    assert {r["id"] for r in after_delete} == surviving

    c.delete(filters={"tag": "yes"})
    assert c.search("alpha beta", k=5, mode="vector", filters={"tag": "yes"}) == []
    c.delete(filters={"tag": "no"})
    assert c.search("alpha beta", k=5, mode="vector", filters={"tag": "yes"}) == []


def test_unfiltered_vector_search_keeps_single_fast_path_call(store, monkeypatch):
    c = store.create("fast")
    c.add([{"text": f"entry number {i}", "metadata": {"tag": "a"}} for i in range(50)])

    calls: list[tuple[int, bool]] = []
    real_index = c._index

    class _IndexSpy:
        def __len__(self) -> int:
            return len(real_index)

        def search(self, vector, count, **kwargs):
            calls.append((count, bool(kwargs.get("exact", False))))
            return real_index.search(vector, count, **kwargs)

    c._index = _IndexSpy()
    monkeypatch.setattr(
        c, "_allowed", lambda *args, **kwargs: pytest.fail("_allowed called without filters")
    )

    results = c.search("entry number 10", k=3, mode="vector")
    assert len(results) == 3
    assert calls == [(3, False)]


def test_selective_filter_widening_past_sqlite_variable_batch(tmp_path):
    s = Store(tmp_path, HashEmbedder(32))
    try:
        c = s.create("large")
        c.add(
            [
                {"text": f"common search query token {i}", "metadata": {"tag": "common"}}
                for i in range(1000)
            ]
        )
        needles = c.add(
            [
                {"text": "rare quartz mineral", "metadata": {"tag": "needle"}},
                {"text": "rare feldspar crystal", "metadata": {"tag": "needle"}},
            ]
        )
        results = c.search(
            "common search query token", k=2, mode="vector", filters={"tag": "needle"}
        )
        assert {r["id"] for r in results} == {m.id for m in needles}
    finally:
        s.close()


@pytest.mark.parametrize("value", ["d", None, ""])
def test_add_rejects_reserved_metadata_without_partial_writes(store, value):
    c = store.create("m")
    with pytest.raises(MemwellError, match="'document_id' is reserved"):
        c.add(
            [
                {"text": "valid first item"},
                {"text": "invalid second item", "metadata": {"document_id": value}},
            ]
        )
    assert c.list()[1] == 0


@pytest.mark.parametrize("replace", [False, True])
def test_update_rejects_reserved_metadata_without_changes(store, replace):
    c = store.create("m")
    memory = c.add([{"text": "hello", "metadata": {"tag": "original"}, "document_id": "d"}])[0]
    with pytest.raises(MemwellError, match="'document_id' is reserved"):
        c.update_metadata(memory.id, {"document_id": "other", "tag": "changed"}, replace=replace)
    saved = c.get(memory.id)
    assert saved.metadata == {"tag": "original"}
    assert saved.document_id == "d"

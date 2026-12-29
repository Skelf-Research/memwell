import io
import json

import pytest

from memwell.cli import main
from memwell.embeddings import HashEmbedder
from memwell.store import Store


def test_collection_backup_round_trip(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source"
    target = tmp_path / "target"
    items = [
        {"text": "café\n" * 300, "metadata": {"tags": ["travel"]}, "document_id": "doc-1"},
        {"text": "meeting notes", "metadata": {}, "document_id": None},
    ]
    store = Store(source, HashEmbedder(32))
    try:
        store.create("notes").add(items, chunk=False)
    finally:
        store.close()

    monkeypatch.setenv("MEMWELL_EMBEDDER", "hash")
    monkeypatch.setenv("MEMWELL_HASH_DIMENSIONS", "32")
    main(["export", "notes", "--data-dir", str(source)])
    exported = capsys.readouterr()
    assert exported.err == ""
    assert [json.loads(line) for line in exported.out.splitlines()] == items

    monkeypatch.setenv("MEMWELL_HASH_DIMENSIONS", "64")
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(exported.out.encode("utf-8"))))
    main(["import", "restored", "--data-dir", str(target)])

    restored_store = Store(target, HashEmbedder(64))
    try:
        restored = restored_store.get("restored")
        memories, total = restored.list()
        assert total == 2  # The long memory was imported without chunking.
        assert [
            {"text": row.text, "metadata": row.metadata, "document_id": row.document_id}
            for row in memories
        ] == items
        assert restored.search("café", mode="vector", k=1)[0]["text"] == items[0]["text"]
    finally:
        restored_store.close()


def test_import_rejects_malformed_line_without_partial_restore(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMWELL_EMBEDDER", "hash")
    monkeypatch.setattr(
        "sys.stdin", io.TextIOWrapper(io.BytesIO(b'{"text":"valid"}\n{"text":42}\n'))
    )

    with pytest.raises(SystemExit) as exc:
        main(["import", "notes", "--data-dir", str(tmp_path)])

    assert exc.value.code == 1
    assert "Line 2" in capsys.readouterr().err
    assert not (tmp_path / "collections" / "notes").exists()


@pytest.mark.parametrize("value", ["doc-1", None, ""])
def test_import_rejects_reserved_metadata_document_id_before_create(
    tmp_path, monkeypatch, capsys, value
):
    monkeypatch.setenv("MEMWELL_EMBEDDER", "hash")
    payload = (
        b'{"text":"valid"}\n'
        + json.dumps({"text": "invalid", "metadata": {"document_id": value}}).encode("utf-8")
        + b"\n"
    )
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(payload)))

    with pytest.raises(SystemExit) as exc:
        main(["import", "notes", "--data-dir", str(tmp_path)])

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "Line 2" in err
    assert "'document_id' is reserved" in err
    assert not (tmp_path / "collections" / "notes").exists()

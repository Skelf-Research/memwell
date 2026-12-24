import pytest

from memwell.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", size=100, overlap=10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ", size=100, overlap=10) == []


def test_long_text_is_split_with_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # Every sentence survives somewhere.
    joined = " ".join(chunks)
    assert "Sentence number 199 is here." in joined


def test_prefers_paragraph_breaks():
    text = ("a" * 150) + "\n\n" + ("b" * 150)
    chunks = chunk_text(text, size=200, overlap=0)
    assert chunks[0] == "a" * 150


def test_neighbouring_chunks_overlap():
    text = " ".join(f"Sentence {i:03d} describes a workshop tool." for i in range(80))
    overlap = 40
    chunks = chunk_text(text, size=200, overlap=overlap)

    assert len(chunks) > 2
    for previous, current in zip(chunks, chunks[1:]):
        # Either chunk can lose one space at the overlap boundary when trimmed.
        assert any(
            previous.endswith(current[:length]) for length in range(overlap - 2, overlap + 1)
        )


def test_text_without_breaks_is_hard_split():
    text = "x" * 2500
    overlap = 100
    chunks = chunk_text(text, size=1000, overlap=overlap)

    assert [len(chunk) for chunk in chunks] == [1000, 1000, 700]
    assert chunks[0] + "".join(chunk[overlap:] for chunk in chunks[1:]) == text


def test_every_word_is_kept():
    words = {f"token{i:03d}" for i in range(500)}
    chunks = chunk_text(" ".join(sorted(words)), size=200, overlap=40)

    assert words <= {word for chunk in chunks for word in chunk.split()}


def test_bad_arguments():
    with pytest.raises(ValueError):
        chunk_text("x", size=0)
    with pytest.raises(ValueError):
        chunk_text("x", size=10, overlap=10)

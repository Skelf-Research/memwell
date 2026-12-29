# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `memwell import` rejects reserved `metadata.document_id` entries while reading the backup, reporting the line number before creating the destination collection.
- String metadata filters no longer match JSON arrays or objects with the same text, preventing unintended deletions (#44).
- Metadata filters distinguish `true` from `1` and `false` from `0`, so deleting by a boolean leaves numeric values intact (#41).
- `document_id` is reserved and rejected as a metadata key, so filters on it are never ambiguous (#28).

### Added

- Self-hosted memory store with an HTTP API and on-disk storage.
- Vector search with USearch (HNSW, cosine), keyword search with SQLite FTS5 (BM25), and
  hybrid search that merges both with reciprocal rank fusion.
- Metadata on every memory with exact-match filters.
- Chunking of long texts, grouped by `document_id` so a whole document can be deleted.
- Pluggable embeddings: a built-in hash embedder, or any OpenAI-compatible embeddings API.
- Docker image and `docker-compose.yml`.

### Fixed

- Invalid `MEMWELL_*` settings are reported at startup with the variable name instead of a traceback or per-request 500s (#24).
- A short response from the embeddings API raises a clear error instead of an empty AssertionError (#27).
- Collection lists include metadata for collections built with a different embedder (#19).
- A failed collection create no longer leaves a half-made collection that blocks retries (#20).
- Filtered vector searches widen the candidate set when the first candidates miss matching
  memories (#11).
- Invalid collection names return 404 on lookup and delete (#5).
- Queries with all-zero embeddings skip vector search (#26).
- Out-of-range memory IDs return 422 (#25).
- Embedding API failures return 502 with a clear message instead of a bare 500 (#21).

[Unreleased]: https://github.com/Skelf-Research/memwell/commits/main

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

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

- Filtered vector searches widen the candidate set when the first candidates miss matching
  memories (#11).
- Invalid collection names return 404 on lookup and delete (#5).

[Unreleased]: https://github.com/Skelf-Research/memwell/commits/main

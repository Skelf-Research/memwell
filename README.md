# memwell

[![CI](https://github.com/Skelf-Research/memwell/actions/workflows/ci.yml/badge.svg)](https://github.com/Skelf-Research/memwell/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/Skelf-Research/memwell)](LICENSE)

memwell is a small, self-hosted memory store for AI agents. You send it text (facts, chat
turns, notes, document chunks) and later search it by meaning, by keyword, or both. It runs
as one process with an HTTP API and keeps everything on local disk.

- **Vector search** with [USearch](https://github.com/unum-cloud/usearch) (HNSW, cosine).
- **Keyword search** with SQLite FTS5 (BM25).
- **Hybrid search** that merges the two with reciprocal rank fusion.
- **Metadata** on every memory, with exact-match filters.
- **Chunking** of long texts, grouped by `document_id` so you can delete a whole document.
- **Pluggable embeddings**: a built-in hash embedder that needs no model or network, or any
  OpenAI-compatible embeddings API (OpenAI, Ollama, vLLM, LM Studio, ...).

Python client: [memwell-python](https://github.com/Skelf-Research/memwell-python).
Docs: <https://skelf-research.github.io/memwell-docs/>.

Status: early (0.1). The API may still change. Not yet published to PyPI; install from source.

## Quick start

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Skelf-Research/memwell
cd memwell
uv run memwell serve            # listens on http://127.0.0.1:8000, data in ./data
```

Or with Docker:

```bash
docker compose up -d            # listens on http://localhost:8000, data in a named volume
```

Then, from another terminal:

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/v1/collections \
  -H 'content-type: application/json' -d '{"name": "assistant"}'

curl -s -X POST localhost:8000/v1/collections/assistant/memories \
  -H 'content-type: application/json' -d '{
    "items": [
      {"text": "The user prefers short answers", "metadata": {"kind": "preference"}},
      {"text": "The user is learning Rust and uses Neovim", "document_id": "chat-42"}
    ]}'

curl -s -X POST localhost:8000/v1/collections/assistant/search \
  -H 'content-type: application/json' -d '{"query": "what is the user learning?", "k": 1}'
```

The last call returns the Rust/Neovim memory with its scores.

The default hash embedder matches on shared words, not meaning: "what editor" will not find
"Neovim". For semantic search, point memwell at a real embedding model (next section).

## Configuration

All settings are environment variables. Copy `.env.example` to `.env` to set them; both
`memwell serve` (when you export them) and `docker compose` read them.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MEMWELL_DATA_DIR` | `./data` | Where collections are stored. |
| `MEMWELL_API_KEY` | unset | If set, `/v1/*` requires `Authorization: Bearer <key>`. |
| `MEMWELL_EMBEDDER` | `hash` | `hash` or `openai` (any OpenAI-compatible API). |
| `MEMWELL_HASH_DIMENSIONS` | `384` | Vector size for the hash embedder. |
| `MEMWELL_EMBED_BASE_URL` | `https://api.openai.com/v1` | Base URL of the embeddings API. |
| `MEMWELL_EMBED_MODEL` | `text-embedding-3-small` | Embedding model name. |
| `MEMWELL_EMBED_API_KEY` | `OPENAI_API_KEY` | Key for the embeddings API, if it needs one. |
| `MEMWELL_CHUNK_SIZE` | `1000` | Max characters per chunk. |
| `MEMWELL_CHUNK_OVERLAP` | `100` | Characters shared between neighbouring chunks. |
| `MEMWELL_HOST` | `127.0.0.1` | Bind address (`0.0.0.0` in Docker). |
| `MEMWELL_PORT` | `8000` | Port. With Docker, use `MEMWELL_PUBLISH_PORT` to change the host port. |

Example with a local [Ollama](https://ollama.com) model:

```bash
ollama pull nomic-embed-text
MEMWELL_EMBEDDER=openai \
MEMWELL_EMBED_BASE_URL=http://localhost:11434/v1 \
MEMWELL_EMBED_MODEL=nomic-embed-text \
uv run memwell serve
```

A collection remembers which embedder built it. If you change the embedder, create a new
collection; memwell refuses to mix vectors from different models.

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Liveness, version, embedder name (no auth). |
| GET | `/v1/collections` | List collections. |
| POST | `/v1/collections` | Create `{name, description?}`. |
| GET | `/v1/collections/{name}` | Collection info and memory count. |
| DELETE | `/v1/collections/{name}` | Delete a collection and its data. |
| POST | `/v1/collections/{name}/memories` | Add `{items: [{text, metadata?, document_id?}], chunk?}`. `?create=true` creates the collection if missing. |
| GET | `/v1/collections/{name}/memories` | List, with `limit`, `offset`, `document_id`. |
| GET | `/v1/collections/{name}/memories/{id}` | Get one memory. |
| PATCH | `/v1/collections/{name}/memories/{id}` | Merge `{metadata}` (or replace with `replace: true`). |
| DELETE | `/v1/collections/{name}/memories/{id}` | Delete one memory. |
| POST | `/v1/collections/{name}/delete` | Delete by `{ids}` and/or `{filter}`, e.g. `{"filter": {"document_id": "chat-42"}}`. |
| POST | `/v1/collections/{name}/search` | `{query, k?, mode?, filter?}`; `mode` is `vector`, `keyword` or `hybrid` (default). |

Interactive OpenAPI docs are served at `/docs` while the server runs.

Filters are exact matches on top-level metadata keys (plus `document_id`), combined with AND.
Invalid collection names are rejected with 400 on `POST /v1/collections` and return 404 on lookups and deletes.

## How it works

Each collection is a directory under `MEMWELL_DATA_DIR/collections/<name>/`:

- `collection.json` - name, embedder and vector size.
- `memories.db` - SQLite: text, metadata JSON, document id, and an FTS5 index over the text.
- `vectors.usearch` - the HNSW vector index, keyed by the SQLite row id.

Adding text splits it into chunks (preferring paragraph and sentence breaks), embeds the
chunks, writes rows to SQLite and vectors to USearch, then saves the index. Hybrid search runs
the vector and keyword searches and ranks the union by reciprocal rank fusion.

You can also use it as a library:

```python
from memwell import HashEmbedder, Store

store = Store("./data", HashEmbedder())
notes = store.get_or_create("notes")
notes.add([{"text": "Standup moved to 10:30", "metadata": {"team": "core"}}])
print(notes.search("when is standup", k=3))
```

Limits to know about:

- One server process per data directory. Writes are serialised per collection.
- The vector index is saved after every write, which is fine for thousands of memories per
  call but not tuned for bulk loads of millions.
- Filtered vector search over-fetches 10x `k` and widens (doubling up to the whole index) if
  fewer than `k` results survive, so very selective filters still return matches at the cost of
  extra work on large collections. Keyword search filters inside SQL.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). To report a
security problem, see [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).

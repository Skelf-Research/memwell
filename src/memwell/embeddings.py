"""Embedders turn text into vectors.

Two are built in:

* ``HashEmbedder`` - feature hashing over words and word pairs. No model, no network, fully
  deterministic. Good for tests, demos and keyword-like similarity; it does not understand
  meaning the way a neural model does.
* ``OpenAICompatibleEmbedder`` - calls any server that implements ``POST /embeddings`` in the
  OpenAI format (OpenAI, Ollama, vLLM, LM Studio, Together, ...).
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

from memwell.config import Settings

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Common English words that carry little meaning on their own. Dropping them keeps the
# hash embedder and keyword queries focused on content words.
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her
    his how i if in into is it its me my no not of on or our she so than that the their them
    then there these they this to was we were what when where which who why will with would
    you your s t""".split()
)


def content_words(text: str) -> list[str]:
    """Lower-cased words of ``text`` without stopwords (all words if every one is a stopword)."""
    words = [w.lower() for w in _TOKEN.findall(text)]
    kept = [w for w in words if w not in STOPWORDS]
    return kept or words


class Embedder(Protocol):
    name: str

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic bag-of-words embedder using the hashing trick."""

    def __init__(self, dimensions: int = 384):
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self._dimensions = dimensions
        self.name = f"hash-{dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _features(self, text: str) -> list[str]:
        words = content_words(text)
        return words + [f"{a} {b}" for a, b in zip(words, words[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                index = value % self._dimensions
                sign = 1.0 if (value >> 63) & 1 else -1.0
                out[row, index] += sign
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class OpenAICompatibleEmbedder:
    """Embedder backed by an OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        batch_size: int = 64,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.name = f"openai:{model}"
        self.batch_size = batch_size
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )
        self._dimensions: int | None = None

    @property
    def dimensions(self) -> int:
        if self._dimensions is None:
            self._dimensions = int(self.embed(["dimension probe"]).shape[1])
        return self._dimensions

    def _post_embeddings(self, batch: list[str]) -> httpx.Response:
        # Imported here: memwell.store imports this module.
        from memwell.store import EmbedderError

        try:
            response = self._client.post("/embeddings", json={"model": self.model, "input": batch})
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise EmbedderError(
                f"Embedding request failed: {exc.response.status_code} "
                f"from {_safe_url(exc.request.url)}"
            ) from exc
        except httpx.TransportError as exc:
            raise EmbedderError(
                f"Could not reach the embeddings API at {_safe_url(self._client.base_url)}: {exc}"
            ) from exc
        return response

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._post_embeddings(batch)
            data = sorted(response.json()["data"], key=lambda d: d.get("index", 0))
            if len(data) != len(batch):
                raise ValueError(
                    f"Embeddings API returned {len(data)} vectors for {len(batch)} inputs"
                )
            rows.extend(d["embedding"] for d in data)
        array = np.asarray(rows, dtype=np.float32)
        if self._dimensions is None and len(rows):
            self._dimensions = int(array.shape[1])
        return array


def _safe_url(url: httpx.URL) -> str:
    """The URL without user info or query string, so no credential ends up in an error."""
    port = f":{url.port}" if url.port else ""
    return f"{url.scheme}://{url.host}{port}{url.path}".rstrip("/")


def make_embedder(settings: Settings) -> Embedder:
    kind = settings.embedder.lower()
    if kind == "hash":
        return HashEmbedder(settings.hash_dimensions)
    if kind == "openai":
        return OpenAICompatibleEmbedder(
            model=settings.embed_model,
            base_url=settings.embed_base_url,
            api_key=settings.embed_api_key,
        )
    raise ValueError(f"Unknown MEMWELL_EMBEDDER {settings.embedder!r}; use 'hash' or 'openai'")

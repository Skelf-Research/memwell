"""Settings, read from environment variables (all prefixed with MEMWELL_)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = _env(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


@dataclass
class Settings:
    data_dir: str = "./data"
    api_key: str | None = None
    embedder: str = "hash"
    embed_model: str = "text-embedding-3-small"
    embed_base_url: str = "https://api.openai.com/v1"
    embed_api_key: str | None = None
    hash_dimensions: int = 384
    chunk_size: int = 1000
    chunk_overlap: int = 100
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> Settings:
        settings = cls(
            data_dir=_env("MEMWELL_DATA_DIR", "./data"),
            api_key=_env("MEMWELL_API_KEY"),
            embedder=_env("MEMWELL_EMBEDDER", "hash"),
            embed_model=_env("MEMWELL_EMBED_MODEL", "text-embedding-3-small"),
            embed_base_url=_env("MEMWELL_EMBED_BASE_URL", "https://api.openai.com/v1"),
            embed_api_key=_env("MEMWELL_EMBED_API_KEY", _env("OPENAI_API_KEY")),
            hash_dimensions=_env_int("MEMWELL_HASH_DIMENSIONS", 384),
            chunk_size=_env_int("MEMWELL_CHUNK_SIZE", 1000),
            chunk_overlap=_env_int("MEMWELL_CHUNK_OVERLAP", 100),
            host=_env("MEMWELL_HOST", "127.0.0.1"),
            port=_env_int("MEMWELL_PORT", 8000),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Reject invalid settings before any server or storage is started."""
        if self.chunk_size <= 0:
            raise ValueError("MEMWELL_CHUNK_SIZE must be greater than 0")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                f"MEMWELL_CHUNK_OVERLAP ({self.chunk_overlap}) must be non-negative and "
                f"smaller than MEMWELL_CHUNK_SIZE ({self.chunk_size})"
            )
        if self.hash_dimensions < 8:
            raise ValueError("MEMWELL_HASH_DIMENSIONS must be at least 8")
        if not 0 < self.port < 65536:
            raise ValueError("MEMWELL_PORT must be between 1 and 65535")

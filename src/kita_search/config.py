"""Configuration for kita-search. Everything comes from the environment.

Shapes only: never commit values. See .env.example.
"""
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class SearchConfig:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", ""))
    ollama_url: str = field(default_factory=lambda: _env("KITA_SEARCH_OLLAMA_URL", "http://127.0.0.1:11434"))
    model: str = field(default_factory=lambda: _env("KITA_SEARCH_MODEL", "nomic-embed-text"))
    dim: int = field(default_factory=lambda: int(_env("KITA_SEARCH_DIM", "768")))
    # 0 = run the model on CPU. That is the default: small embedding models
    # are fast enough on CPU, and they never compete with GPU work. Unset
    # (empty) lets Ollama decide; a number offloads that many layers.
    num_gpu: str = field(default_factory=lambda: _env("KITA_SEARCH_NUM_GPU", "0"))
    keep_alive: str = field(default_factory=lambda: _env("KITA_SEARCH_KEEP_ALIVE", "30m"))
    # Query-time embedding must be fast or skipped; batch embedding may wait.
    query_timeout: float = field(default_factory=lambda: float(_env("KITA_SEARCH_QUERY_TIMEOUT", "2.0")))
    batch_timeout: float = field(default_factory=lambda: float(_env("KITA_SEARCH_BATCH_TIMEOUT", "120")))
    batch_size: int = field(default_factory=lambda: int(_env("KITA_SEARCH_BATCH_SIZE", "32")))
    poll_seconds: float = field(default_factory=lambda: float(_env("KITA_SEARCH_POLL_SECONDS", "30")))
    phrase_max_chars: int = field(default_factory=lambda: int(_env("KITA_SEARCH_PHRASE_MAX_CHARS", "80")))

    def ollama_options(self) -> dict:
        return {} if self.num_gpu.strip() == "" else {"num_gpu": int(self.num_gpu)}

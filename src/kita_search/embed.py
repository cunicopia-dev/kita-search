"""Text to vectors through Ollama's /api/embed. Stdlib only.

Any failure (Ollama down, model missing, timeout, wrong dimensions) raises
EmbeddingUnavailable. Callers catch it and degrade: search runs keyword +
trigram only and says so; the worker leaves rows queued and retries.
"""
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .config import SearchConfig


class EmbeddingUnavailable(Exception):
    """The embedding model could not answer. Semantic search is skipped."""


@dataclass(frozen=True)
class ModelProfile:
    """Task prefixes a model was trained with. Wrong prefixes cost recall."""
    query_prefix: str = ""
    document_prefix: str = ""


# Add a model here before you switch to it. Unknown models get no prefixes.
PROFILES = {
    "nomic-embed-text": ModelProfile("search_query: ", "search_document: "),
    "embeddinggemma": ModelProfile("task: search result | query: ", "title: none | text: "),
    "mxbai-embed-large": ModelProfile("Represent this sentence for searching relevant passages: ", ""),
    "all-minilm": ModelProfile("", ""),
    "qwen3-embedding": ModelProfile(
        "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery:", ""),
}


def profile_for(model: str) -> ModelProfile:
    base = model.split(":", 1)[0]
    return PROFILES.get(model) or PROFILES.get(base) or ModelProfile()


class OllamaEmbedder:
    """Embeds with a local Ollama. CPU by default (num_gpu=0)."""

    def __init__(self, config: Optional[SearchConfig] = None):
        self.config = config or SearchConfig()
        self.profile = profile_for(self.config.model)

    # Public API ------------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed stored documents (batch). Uses the document prefix."""
        out: List[List[float]] = []
        size = max(1, self.config.batch_size)
        for i in range(0, len(texts), size):
            chunk = [self.profile.document_prefix + t for t in texts[i:i + size]]
            out.extend(self._embed(chunk, self.config.batch_timeout))
        return out

    def embed_query(self, text: str, mode: str = "phrase") -> List[float]:
        """Embed a query. A phrase gets the query prefix; a whole document is
        compared document-to-document, so it gets the document prefix."""
        prefix = self.profile.query_prefix if mode == "phrase" else self.profile.document_prefix
        return self._embed([prefix + text], self.config.query_timeout)[0]

    # Transport -------------------------------------------------------------

    def _embed(self, inputs: List[str], timeout: float) -> List[List[float]]:
        payload = {
            "model": self.config.model,
            "input": inputs,
            "truncate": True,
            "keep_alive": self.config.keep_alive,
        }
        options = self.config.ollama_options()
        if options:
            payload["options"] = options
        req = urllib.request.Request(
            self.config.ollama_url.rstrip("/") + "/api/embed",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.load(resp)
        except urllib.error.HTTPError as e:
            detail = e.read()[:200].decode(errors="replace")
            raise EmbeddingUnavailable(f"ollama HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            raise EmbeddingUnavailable(f"ollama unreachable at {self.config.ollama_url}: {e}") from e
        vectors = body.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise EmbeddingUnavailable("ollama returned no embeddings")
        for v in vectors:
            if len(v) != self.config.dim:
                raise EmbeddingUnavailable(
                    f"{self.config.model} returned {len(v)} dims, column is vector({self.config.dim})")
        return vectors


def to_pgvector(vec: Sequence[float]) -> str:
    """pgvector's text form. Cast with ::vector; no client library needed."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"

"""The Ollama client: CPU default, prefixes, batching, and every way it can
fail turning into EmbeddingUnavailable. A fake Ollama runs in a thread."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kita_search import EmbeddingUnavailable, OllamaEmbedder, SearchConfig, profile_for, to_pgvector


class FakeOllama:
    def __init__(self, dim=4, status=200, delay=0.0, dims_override=None):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                time.sleep(delay)
                if status != 200:
                    self.send_response(status)
                    self.end_headers()
                    self.wfile.write(b'{"error":"model not found"}')
                    return
                d = dims_override or dim
                out = {"embeddings": [[float(i)] * d for i, _ in enumerate(body["input"])]}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    servers = []

    def make(**kw):
        s = FakeOllama(**kw)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def cfg(url, **kw):
    base = dict(ollama_url=url, model="nomic-embed-text", dim=4, num_gpu="0", query_timeout=0.5,
                batch_timeout=2.0, batch_size=32)
    base.update(kw)
    return SearchConfig(**base)


def test_cpu_is_the_default(fake):
    srv = fake()
    OllamaEmbedder(cfg(srv.url)).embed_query("hi")
    assert srv.requests[0][1]["options"] == {"num_gpu": 0}
    assert SearchConfig().num_gpu == "0"


def test_blank_num_gpu_lets_ollama_decide(fake):
    srv = fake()
    OllamaEmbedder(cfg(srv.url, num_gpu="")).embed_query("hi")
    assert "options" not in srv.requests[0][1]


def test_nomic_prefixes(fake):
    srv = fake()
    e = OllamaEmbedder(cfg(srv.url))
    e.embed_query("oauth expiry", mode="phrase")
    e.embed_query("a whole pitch", mode="document")
    e.embed_documents(["stored doc"])
    inputs = [r[1]["input"] for r in srv.requests]
    assert inputs == [["search_query: oauth expiry"], ["search_document: a whole pitch"],
                      ["search_document: stored doc"]]
    assert all(r[1]["truncate"] is True for r in srv.requests)
    assert srv.requests[0][0] == "/api/embed"


def test_profile_lookup_ignores_tag():
    assert profile_for("nomic-embed-text:latest").query_prefix == "search_query: "
    assert profile_for("some-unknown-model").query_prefix == ""


def test_batches(fake):
    srv = fake()
    out = OllamaEmbedder(cfg(srv.url, batch_size=2)).embed_documents(["a", "b", "c", "d", "e"])
    assert len(out) == 5
    assert [len(r[1]["input"]) for r in srv.requests] == [2, 2, 1]


def test_unreachable_is_unavailable_and_fast():
    t = time.time()
    with pytest.raises(EmbeddingUnavailable, match="unreachable"):
        OllamaEmbedder(cfg("http://127.0.0.1:1")).embed_query("hi")
    assert time.time() - t < 1.0


def test_http_error_is_unavailable(fake):
    srv = fake(status=404)
    with pytest.raises(EmbeddingUnavailable, match="HTTP 404"):
        OllamaEmbedder(cfg(srv.url)).embed_query("hi")


def test_timeout_is_unavailable(fake):
    srv = fake(delay=1.5)
    t = time.time()
    with pytest.raises(EmbeddingUnavailable):
        OllamaEmbedder(cfg(srv.url, query_timeout=0.3)).embed_query("hi")
    assert time.time() - t < 1.2


def test_wrong_dimensions_is_unavailable(fake):
    srv = fake(dims_override=3)
    with pytest.raises(EmbeddingUnavailable, match="3 dims"):
        OllamaEmbedder(cfg(srv.url)).embed_documents(["x"])


def test_pgvector_text_form():
    assert to_pgvector([1, 0.5, -2]) == "[1.0,0.5,-2.0]"

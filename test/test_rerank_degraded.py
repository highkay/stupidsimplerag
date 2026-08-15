"""Tests for APIReranker degraded fallback signaling (T0.3).

When the rerank gateway fails (e.g. HTTP 429) or returns nothing usable, the
reranker silently falls back to retrieval order. These tests lock the new
`degraded` state flag and the `rerank_degraded` response field.
"""

import httpx
from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode

from app import core
from app.models import ChatResponse


def _build_reranker(monkeypatch, top_n: int = 5) -> core.APIReranker:
    """Construct an APIReranker without touching the network."""
    monkeypatch.setenv("RERANK_MODEL", "bge-reranker-v2-m3")
    monkeypatch.setenv("RERANK_API_URL", "http://rerank.test/v1/rerank")
    monkeypatch.setattr(
        core, "_get_rerank_clients", lambda timeout: (None, None, None, None)
    )
    return core.APIReranker(top_n=top_n)


def _sample_nodes() -> list[NodeWithScore]:
    return [
        NodeWithScore(node=TextNode(text="alpha"), score=0.9),
        NodeWithScore(node=TextNode(text="beta"), score=0.5),
        NodeWithScore(node=TextNode(text="gamma"), score=0.1),
    ]


def test_default_not_degraded(monkeypatch):
    reranker = _build_reranker(monkeypatch, top_n=5)

    assert reranker.degraded is False


def test_degraded_on_http_error(monkeypatch):
    reranker = _build_reranker(monkeypatch, top_n=2)
    nodes = _sample_nodes()

    response = httpx.Response(
        429,
        request=httpx.Request("POST", "http://rerank.test/v1/rerank"),
        json={"error": {"message": "Too Many Requests"}},
    )

    def _raise_429(payload, headers):
        raise httpx.HTTPStatusError(
            "429 Too Many Requests",
            request=response.request,
            response=response,
        )

    monkeypatch.setattr(reranker, "_perform_rerank_request", _raise_429)

    result = reranker.postprocess_nodes(nodes, QueryBundle("test query"))

    # Fallback order semantics unchanged: top_n slice in retrieval order.
    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert result[0].score == 0.9
    assert result[1].score == 0.5
    # Degradation must now be visible to callers.
    assert reranker.degraded is True


def test_degraded_on_empty_rerank_results(monkeypatch):
    reranker = _build_reranker(monkeypatch, top_n=2)
    nodes = _sample_nodes()

    monkeypatch.setattr(
        reranker, "_perform_rerank_request", lambda payload, headers: {"results": []}
    )

    result = reranker.postprocess_nodes(nodes, QueryBundle("test query"))

    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert reranker.degraded is True


def test_chat_response_field():
    response = ChatResponse(answer="a", sources=[])

    assert response.rerank_degraded is False
    assert response.model_dump()["rerank_degraded"] is False

"""Tests for APIReranker degraded fallback signaling (T0.3).

When the rerank gateway fails (e.g. HTTP 429) or returns nothing usable, the
reranker silently falls back to retrieval order. These tests lock the new
`degraded` state flag and the `rerank_degraded` response field.
"""

from types import SimpleNamespace

import httpx
import pytest
from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode
from tenacity.wait import wait_exponential_jitter, wait_none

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


def test_rerank_retry_wait_uses_jitter():
    """CQ-08: both sync and async rerank HTTP retry decorators must use a
    jittered exponential backoff to spread thundering-herd retries."""
    sync_wait = core.APIReranker._perform_rerank_request.retry.wait
    async_wait = core.APIReranker._aperform_rerank_request.retry.wait

    assert isinstance(sync_wait, wait_exponential_jitter)
    assert isinstance(async_wait, wait_exponential_jitter)
    assert sync_wait.jitter > 0


def test_rerank_retries_then_degrades(monkeypatch):
    """CQ-08: a failing gateway is retried RERANK_MAX_RETRIES times before the
    reranker degrades to retrieval order."""
    reranker = _build_reranker(monkeypatch, top_n=2)
    nodes = _sample_nodes()

    class AlwaysFails:
        def __init__(self):
            self.calls = 0

        def post(self, *args, **kwargs):
            self.calls += 1
            response = httpx.Response(
                500,
                request=httpx.Request("POST", "http://rerank.test/v1/rerank"),
                json={"error": {"message": "boom"}},
            )
            raise httpx.HTTPStatusError(
                "500 Internal Server Error",
                request=response.request,
                response=response,
            )

    failing_client = AlwaysFails()
    monkeypatch.setattr(reranker, "_http_client", failing_client)
    # Neutralize the real backoff sleep; jittered wait strategy is already
    # covered by test_rerank_retry_wait_uses_jitter.
    reranker._perform_rerank_request.retry.sleep = lambda seconds: None

    result = reranker.postprocess_nodes(nodes, QueryBundle("test query"))

    assert failing_client.calls == core.RERANK_MAX_RETRIES
    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert reranker.degraded is True


def test_chat_response_field():
    response = ChatResponse(answer="a", sources=[])

    assert response.rerank_degraded is False
    assert response.model_dump()["rerank_degraded"] is False


def _http_status_error(status: int, message: str = "boom") -> httpx.HTTPStatusError:
    response = httpx.Response(
        status,
        request=httpx.Request("POST", "http://rerank.test/v1/rerank"),
        json={"error": {"message": message}},
    )
    return httpx.HTTPStatusError(message, request=response.request, response=response)


def _openai_status_error(status: int, message: str = "boom"):
    from openai import APIStatusError

    request = httpx.Request("POST", "http://rerank.test/v1/chat/completions")
    return APIStatusError(
        message=message,
        response=httpx.Response(status, request=request),
        body=None,
    )


def _build_chat_reranker(monkeypatch, top_n: int = 2) -> core.APIReranker:
    """Construct an APIReranker in chat-completions mode without network."""
    monkeypatch.setenv("RERANK_MODEL", "bge-reranker-v2-m3")
    monkeypatch.setenv("RERANK_API_URL", "http://gateway.test/v1")
    monkeypatch.setattr(
        core, "_get_rerank_clients", lambda timeout: (None, None, None, None)
    )
    return core.APIReranker(top_n=top_n)


def _chat_rerank_response(content: str = '[{"index": 1, "relevance_score": 9.0}]'):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class _AlwaysFailsCompletions:
    def __init__(self, error: Exception):
        self.error = error
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        raise self.error


class _AlwaysFailsAsyncCompletions:
    def __init__(self, error: Exception):
        self.error = error
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        raise self.error


class _SequenceCompletions:
    def __init__(self, errors, response):
        self.errors = list(errors)
        self.response = response
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.response


class _FailingPostClient:
    def __init__(self, error: Exception):
        self.error = error
        self.calls = 0

    def post(self, *args, **kwargs):
        self.calls += 1
        raise self.error


def test_rerank_retry_predicate_matrix():
    predicate = core.APIReranker._should_retry_rerank_error

    assert predicate(httpx.ReadTimeout("slow")) is True
    assert predicate(httpx.ConnectError("down")) is True
    assert predicate(_http_status_error(429)) is True
    assert predicate(_http_status_error(500)) is True
    assert predicate(_http_status_error(503)) is True
    assert predicate(_http_status_error(400)) is False
    assert predicate(_http_status_error(401)) is False
    assert predicate(_http_status_error(404)) is False
    assert predicate(_http_status_error(422)) is False
    assert predicate(_openai_status_error(429)) is True
    assert predicate(_openai_status_error(500)) is True
    assert predicate(_openai_status_error(400)) is False
    assert predicate(_openai_status_error(401)) is False
    assert predicate(_openai_status_error(404)) is False
    assert predicate(_openai_status_error(422)) is False


def test_rerank_http_400_is_not_retried(monkeypatch):
    reranker = _build_reranker(monkeypatch, top_n=2)
    failing_client = _FailingPostClient(_http_status_error(400, "bad request"))
    monkeypatch.setattr(reranker, "_http_client", failing_client)

    result = reranker.postprocess_nodes(_sample_nodes(), QueryBundle("test query"))

    assert failing_client.calls == 1
    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert reranker.degraded is True


def test_chat_rerank_400_is_not_retried(monkeypatch):
    reranker = _build_chat_reranker(monkeypatch, top_n=2)
    completions = _AlwaysFailsCompletions(_openai_status_error(400, "bad request"))
    reranker._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = reranker.postprocess_nodes(_sample_nodes(), QueryBundle("test query"))

    assert completions.calls == 1
    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert reranker.degraded is True


def test_chat_rerank_retries_then_succeeds(monkeypatch):
    reranker = _build_chat_reranker(monkeypatch, top_n=2)
    monkeypatch.setattr(core, "RERANK_MAX_RETRIES", 2)
    monkeypatch.setattr(core, "wait_exponential_jitter", lambda **kwargs: wait_none())
    completions = _SequenceCompletions(
        [_openai_status_error(503, "busy")], _chat_rerank_response()
    )
    reranker._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = reranker.postprocess_nodes(_sample_nodes(), QueryBundle("test query"))

    assert completions.calls == 2
    assert [n.node.get_content() for n in result] == ["beta"]
    assert reranker.degraded is False


def test_chat_rerank_stops_after_retry_budget(monkeypatch):
    reranker = _build_chat_reranker(monkeypatch, top_n=2)
    monkeypatch.setattr(core, "RERANK_MAX_RETRIES", 2)
    monkeypatch.setattr(core, "wait_exponential_jitter", lambda **kwargs: wait_none())
    completions = _AlwaysFailsCompletions(_openai_status_error(500, "upstream error"))
    reranker._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = reranker.postprocess_nodes(_sample_nodes(), QueryBundle("test query"))

    assert completions.calls == 2
    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert reranker.degraded is True


@pytest.mark.asyncio
async def test_async_chat_rerank_retries_transient_errors(monkeypatch):
    reranker = _build_chat_reranker(monkeypatch, top_n=2)
    monkeypatch.setattr(core, "RERANK_MAX_RETRIES", 2)
    monkeypatch.setattr(core, "wait_exponential_jitter", lambda **kwargs: wait_none())
    completions = _AlwaysFailsAsyncCompletions(
        _openai_status_error(502, "bad gateway")
    )
    reranker._aclient = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = await reranker._acall_chat_rerank(_sample_nodes(), QueryBundle("q"))

    assert completions.calls == 2
    assert [n.node.get_content() for n in result] == ["alpha", "beta"]
    assert reranker.degraded is True

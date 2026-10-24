"""Behavioral tests for jittered retry backoff (CQ-08).

These tests capture the actual sleep delays produced by each retry layer and
assert jitter is present: with ``random`` patched to a fixed value, a
non-jittered strategy yields the exact base backoff while a jittered one
yields the base scaled/offset by the fixed random draw.
"""

import asyncio
import random

import httpx
import pytest
from llama_index.core.schema import TextNode

from app import ingest, main
from app.ingest import analyze_document
from app.models import ChatRequest, LLMAnalysis
from app.openai_utils import EmptyLLMResponseError


class _FakeAnalyzerExtractor:
    """Fails a fixed number of times, then returns a valid analysis."""

    def __init__(self, failures: int):
        self._failures = failures
        self.calls = 0

    async def acomplete(self, _prompt):
        self.calls += 1
        if self.calls <= self._failures:
            raise EmptyLLMResponseError("no usable content")
        return LLMAnalysis(summary="摘要", table_narrative="", keywords=["k1"])


@pytest.mark.asyncio
async def test_analyze_document_backoff_is_jittered(monkeypatch):
    monkeypatch.setattr(ingest, "extractor_llm", _FakeAnalyzerExtractor(failures=2))
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(random, "random", lambda: 0.25)

    analysis = await analyze_document("一份测试文档正文")

    assert analysis.keywords == ["k1"]
    backoff = ingest._llm_retry_backoff
    assert len(sleeps) == 2
    # Jitter formula: backoff * attempt * (0.5 + random.random()).
    assert sleeps[0] == pytest.approx(backoff * 1 * 0.75)
    assert sleeps[1] == pytest.approx(backoff * 2 * 0.75)


@pytest.mark.asyncio
async def test_insert_nodes_retry_backoff_is_jittered(monkeypatch):
    state = {"calls": 0}

    async def flaky_insert(nodes):
        state["calls"] += 1
        if state["calls"] <= 2:
            raise RuntimeError("transient qdrant failure")

    monkeypatch.setattr(main, "insert_nodes", flaky_insert)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(random, "uniform", lambda _a, _b: 0.25)

    await main._insert_nodes_with_retry([TextNode(text="chunk")])

    assert state["calls"] == 3
    backoff = main.INSERT_RETRY_BACKOFF
    assert len(sleeps) == 2
    # Jittered exponential wait: base + uniform(0, jitter).
    assert sleeps[0] == pytest.approx(backoff + 0.25)
    assert sleeps[1] == pytest.approx(backoff * 2 + 0.25)


@pytest.mark.asyncio
async def test_chat_skip_generation_retry_backoff_is_jittered(monkeypatch):
    main.CACHE.clear()
    try:
        state = {"calls": 0}

        async def flaky_retrieve(_query_bundle):
            state["calls"] += 1
            if state["calls"] <= 2:
                raise httpx.ReadTimeout("gateway timeout")
            return []

        retriever = type("FakeRetriever", (), {})()
        retriever.aretrieve = flaky_retrieve
        engine = type("FakeEngine", (), {})()
        engine._retriever = retriever
        engine._node_postprocessors = []
        monkeypatch.setattr(main, "get_query_engine", lambda **kwargs: engine)

        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(random, "uniform", lambda _a, _b: 0.25)
        monkeypatch.setattr(main, "QUERY_MAX_RETRIES", 4)

        response = await main.chat_api(
            ChatRequest(query="测试", skip_generation=True)
        )

        assert state["calls"] == 3
        backoff = main.QUERY_RETRY_BACKOFF
        assert len(sleeps) == 2
        assert sleeps[0] == pytest.approx(backoff + 0.25)
        assert sleeps[1] == pytest.approx(backoff * 2 + 0.25)
        assert response.answer
    finally:
        main.CACHE.clear()

class _AlwaysFailExtractor:
    def __init__(self, exc: Exception):
        self._exc = exc
        self.calls = 0

    async def acomplete(self, _prompt):
        self.calls += 1
        raise self._exc


def _api_status_error(status: int, message: str):
    import httpx
    from openai import APIStatusError

    request = httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return APIStatusError(message=message, response=httpx.Response(status, request=request), body=None)


@pytest.mark.asyncio
async def test_analyze_document_aborts_on_permanent_error(monkeypatch):
    from app.ingest import DocumentAnalysisError

    extractor = _AlwaysFailExtractor(_api_status_error(403, "Authorization failed"))
    monkeypatch.setattr(ingest, "extractor_llm", extractor)

    with pytest.raises(DocumentAnalysisError) as exc_info:
        await analyze_document("一份测试文档正文")

    assert extractor.calls == 1
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_analyze_document_aborts_on_pool_exhaustion_but_stays_retryable(monkeypatch):
    from app.ingest import DocumentAnalysisError
    from app.openai_utils import LLMPoolExhaustedError

    extractor = _AlwaysFailExtractor(LLMPoolExhaustedError("no healthy capacity"))
    monkeypatch.setattr(ingest, "extractor_llm", extractor)

    with pytest.raises(DocumentAnalysisError) as exc_info:
        await analyze_document("一份测试文档正文")

    assert extractor.calls == 1
    assert exc_info.value.retryable is True

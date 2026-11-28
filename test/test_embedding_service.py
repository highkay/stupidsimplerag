import asyncio

import pytest
import httpx

from app import core
from app.embedding_budget import EmbeddingTokenCounter, get_embedding_input_token_budget


def _fake_embedding_response(inputs):
    return [{"embedding": [float(index), float(len(text))]} for index, text in enumerate(inputs, 1)]


def test_openai_compatible_embedding_applies_query_and_document_prefixes(monkeypatch):
    model = core.OpenAICompatibleEmbedding(
        model="jina-embeddings-v5-text-small-retrieval",
        api_key=None,
        api_base="http://embedding:8080/v1",
        dimensions=1024,
        query_prefix="Query:",
        text_prefix="Document:",
    )
    captured: list[list[str]] = []

    monkeypatch.setattr(
        model,
        "_send_embedding_request",
        lambda inputs: captured.append(list(inputs)) or _fake_embedding_response(inputs),
    )

    assert model._get_query_embedding("立讯精密") == [1.0, float(len("Query: 立讯精密"))]
    assert model._get_text_embedding("正文段落") == [1.0, float(len("Document: 正文段落"))]
    assert model._get_text_embeddings(["段落A", "段落B"]) == [
        [1.0, float(len("Document: 段落A"))],
        [2.0, float(len("Document: 段落B"))],
    ]
    assert captured == [
        ["Query: 立讯精密"],
        ["Document: 正文段落"],
        ["Document: 段落A", "Document: 段落B"],
    ]


def test_openai_compatible_embedding_leaves_inputs_unchanged_without_prefixes(monkeypatch):
    model = core.OpenAICompatibleEmbedding(
        model="text-embedding-3-small",
        api_key="sk-test",
        api_base="https://api.example.com/v1",
        dimensions=1536,
    )
    captured: list[list[str]] = []

    monkeypatch.setattr(
        model,
        "_send_embedding_request",
        lambda inputs: captured.append(list(inputs)) or _fake_embedding_response(inputs),
    )

    model._get_query_embedding("hello")
    model._get_text_embeddings(["alpha", "beta"])
    assert captured == [["hello"], ["alpha", "beta"]]


def test_openai_compatible_embedding_splits_large_batches(monkeypatch):
    monkeypatch.setattr(core, "EMBEDDING_REQUEST_BATCH_SIZE", 2)
    model = core.OpenAICompatibleEmbedding(
        model="jina-embeddings-v5-text-small-retrieval",
        api_key=None,
        api_base="http://embedding:8080/v1",
        dimensions=1024,
    )
    captured: list[list[str]] = []

    monkeypatch.setattr(
        model,
        "_send_embedding_request",
        lambda inputs: captured.append(list(inputs)) or _fake_embedding_response(inputs),
    )

    result = model._get_text_embeddings(["A", "B", "C", "D", "E"])

    assert result == [
        [1.0, 1.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [2.0, 1.0],
        [1.0, 1.0],
    ]
    assert captured == [["A", "B"], ["C", "D"], ["E"]]


@pytest.mark.asyncio
async def test_openai_compatible_embedding_limits_async_request_concurrency(monkeypatch):
    monkeypatch.setattr(core, "EMBEDDING_CONCURRENCY", 1)
    model = core.OpenAICompatibleEmbedding(
        model="jina-embeddings-v5-text-small-retrieval",
        api_key=None,
        api_base="http://embedding:8080/v1",
        dimensions=1024,
    )

    in_flight = 0
    max_in_flight = 0

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"embedding": [1.0, 2.0]}]}

    async def _fake_post(*args, **kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _Response()

    monkeypatch.setattr(model._aclient, "post", _fake_post)

    await asyncio.gather(
        model._aget_text_embedding("first"),
        model._aget_text_embedding("second"),
        model._aget_text_embedding("third"),
    )

    assert max_in_flight == 1


class _FakeEmbeddingResponse:
    def __init__(self, data: list[dict]):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": self._data}


def _build_embedding_model(monkeypatch, *, request_batch_size: int, concurrency: int):
    monkeypatch.setattr(core, "EMBEDDING_REQUEST_BATCH_SIZE", request_batch_size)
    monkeypatch.setattr(core, "EMBEDDING_CONCURRENCY", concurrency)
    model = core.OpenAICompatibleEmbedding(
        model="jina-embeddings-v5-text-small-retrieval",
        api_key=None,
        api_base="http://embedding:8080/v1",
        dimensions=1024,
    )
    model._max_retries = 1
    model._retry_backoff = 0.0
    return model


@pytest.mark.asyncio
async def test_openai_compatible_embedding_dispatches_sub_batches_concurrently(monkeypatch):
    request_batch_size = 4
    concurrency = 2
    model = _build_embedding_model(
        monkeypatch, request_batch_size=request_batch_size, concurrency=concurrency
    )
    texts = [str(index) for index in range(12)]
    batch_count = len(texts) // request_batch_size

    in_flight = 0
    max_in_flight = 0
    completion_order: list[list[str]] = []
    peak = asyncio.Event()

    async def _fake_post(*args, **kwargs):
        nonlocal in_flight, max_in_flight
        inputs = kwargs["json"]["input"]
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= concurrency:
            peak.set()
        # no wall-clock sleeps: the gate releases once the semaphore admits
        # the expected number of concurrent calls, and the per-batch yield
        # counts deterministically invert completion order versus batch order
        await peak.wait()
        for _ in range(batch_count - (int(inputs[0]) // request_batch_size)):
            await asyncio.sleep(0)
        in_flight -= 1
        completion_order.append(inputs)
        return _FakeEmbeddingResponse([{"embedding": [float(text)]} for text in inputs])

    monkeypatch.setattr(model._aclient, "post", _fake_post)

    result = await asyncio.wait_for(model._aget_text_embeddings(texts), timeout=5)

    assert max_in_flight == concurrency
    assert result == [[float(index)] for index in range(12)]
    assert [batch[0] for batch in completion_order] != ["0", "4", "8"]


@pytest.mark.asyncio
async def test_openai_compatible_embedding_respects_sub_batch_concurrency_bound(monkeypatch):
    model = _build_embedding_model(
        monkeypatch, request_batch_size=4, concurrency=1
    )
    texts = [str(index) for index in range(12)]

    in_flight = 0
    max_in_flight = 0

    async def _fake_post(*args, **kwargs):
        nonlocal in_flight, max_in_flight
        inputs = kwargs["json"]["input"]
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        for _ in range(3):
            await asyncio.sleep(0)
        in_flight -= 1
        return _FakeEmbeddingResponse([{"embedding": [float(text)]} for text in inputs])

    monkeypatch.setattr(model._aclient, "post", _fake_post)

    result = await model._aget_text_embeddings(texts)

    assert max_in_flight == 1
    assert result == [[float(index)] for index in range(12)]


@pytest.mark.asyncio
async def test_openai_compatible_embedding_falls_back_to_per_item_on_count_mismatch(monkeypatch):
    model = _build_embedding_model(
        monkeypatch, request_batch_size=4, concurrency=2
    )
    calls: list[list[str]] = []

    async def _fake_post(*args, **kwargs):
        inputs = kwargs["json"]["input"]
        calls.append(list(inputs))
        # a provider that returns fewer vectors than inputs forces the fallback
        response_inputs = inputs[:1] if len(inputs) > 1 else inputs
        return _FakeEmbeddingResponse(
            [{"embedding": [float(text)]} for text in response_inputs]
        )

    monkeypatch.setattr(model._aclient, "post", _fake_post)

    result = await model._aget_text_embeddings(["1", "2", "3", "4"])

    assert result == [[1.0], [2.0], [3.0], [4.0]]
    assert calls == [["1", "2", "3", "4"], ["1"], ["2"], ["3"], ["4"]]


@pytest.mark.asyncio
async def test_openai_compatible_embedding_propagates_single_sub_batch_failure(monkeypatch):
    model = _build_embedding_model(
        monkeypatch, request_batch_size=4, concurrency=2
    )
    model._max_retries = 2
    texts = [str(index) for index in range(12)]
    failed_attempts = 0

    async def _fake_post(*args, **kwargs):
        nonlocal failed_attempts
        inputs = kwargs["json"]["input"]
        if inputs[0] == "4":
            failed_attempts += 1
            raise httpx.ConnectError("embedding transport down")
        return _FakeEmbeddingResponse([{"embedding": [float(text)]} for text in inputs])

    monkeypatch.setattr(model._aclient, "post", _fake_post)

    with pytest.raises(httpx.ConnectError):
        await model._aget_text_embeddings(texts)

    # retries are exhausted on the failing sub-batch and never silently dropped
    assert failed_attempts == 2


def test_init_embedding_model_uses_compat_client_when_prefixes_enabled(monkeypatch):
    monkeypatch.setattr(core, "embedding_query_prefix", "Query:")
    monkeypatch.setattr(core, "embedding_document_prefix", "Document:")
    monkeypatch.setattr(core, "embedding_dim", 1024)
    monkeypatch.setattr(core, "embedding_base", "http://embedding:8080/v1")
    monkeypatch.setattr(core, "embedding_key", None)
    monkeypatch.setattr(core, "embedding_timeout", 75.0)

    def _unexpected_openai_embedding(**kwargs):
        raise AssertionError("OpenAIEmbedding should not be used when prefixes are configured")

    monkeypatch.setattr(core, "OpenAIEmbedding", _unexpected_openai_embedding)
    monkeypatch.setenv("EMBEDDING_MODEL", "jina-embeddings-v5-text-small-retrieval")

    model = core._init_embedding_model()

    assert isinstance(model, core.FixedDimensionEmbedding)
    assert isinstance(model._base_model, core.OpenAICompatibleEmbedding)
    assert model._base_model._query_prefix == "Query: "
    assert model._base_model._text_prefix == "Document: "
    assert model._base_model._timeout == 75.0


def test_embedding_token_counter_uses_tokenize_endpoint_and_prefix(monkeypatch):
    counter = EmbeddingTokenCounter(
        api_base="http://embedding:8080/v1",
        api_key="sk-test",
        timeout=5.0,
        text_prefix="Document:",
    )
    captured = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"tokens": [1, 2, 3, 4]}

    def _fake_post(url, json=None, headers=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _Response()

    monkeypatch.setattr(counter._client, "post", _fake_post)

    assert counter.count("正文段落") == 4
    assert captured["url"] == "http://embedding:8080/tokenize"
    assert captured["json"] == {"content": "Document: 正文段落"}
    assert captured["headers"]["Authorization"] == "Bearer sk-test"


def test_embedding_token_counter_recovers_after_transient_http_error(monkeypatch):
    counter = EmbeddingTokenCounter(
        api_base="http://embedding:8080/v1",
        api_key=None,
        timeout=5.0,
        text_prefix="Document:",
    )
    calls = {"count": 0}

    class _ErrorResponse:
        status_code = 500
        request = httpx.Request("POST", "http://embedding:8080/tokenize")

        def raise_for_status(self):
            raise httpx.HTTPStatusError(
                "boom",
                request=self.request,
                response=self,
            )

    class _OkResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"tokens": [1, 2, 3]}

    def _fake_post(*args, **kwargs):
        calls["count"] += 1
        return _ErrorResponse() if calls["count"] == 1 else _OkResponse()

    monkeypatch.setattr(counter._client, "post", _fake_post)

    assert counter.count("first") is None
    assert counter.count("second") == 3


def test_embedding_token_budget_prefers_explicit_env(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MAX_INPUT_TOKENS", "3500")
    monkeypatch.setenv("EMBEDDING_CONTEXT_WINDOW", "8192")
    monkeypatch.setenv("EMBEDDING_SERVER_PARALLEL", "4")

    assert get_embedding_input_token_budget() == 3500


def test_embedding_token_budget_derives_from_context_and_parallel(monkeypatch):
    monkeypatch.delenv("EMBEDDING_MAX_INPUT_TOKENS", raising=False)
    monkeypatch.setenv("EMBEDDING_CONTEXT_WINDOW", "8192")
    monkeypatch.setenv("EMBEDDING_SERVER_PARALLEL", "2")

    assert get_embedding_input_token_budget() == 3481

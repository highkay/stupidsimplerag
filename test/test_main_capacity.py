import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from cachetools import TTLCache
from unittest.mock import AsyncMock, patch

from app import main as main_module
from app import openai_utils as ou


def test_is_transient_query_error():
    assert main_module._is_transient_query_error(ou.LLMPoolExhaustedError("x")) is False
    assert main_module._is_transient_query_error(ou.EmptyLLMResponseError("x")) is False
    assert (
        main_module._is_transient_query_error(json.JSONDecodeError("x", "", 0))
        is False
    )
    assert main_module._is_transient_query_error(ValueError("x")) is False
    assert main_module._is_transient_query_error(httpx.ConnectError("x")) is True
    assert main_module._is_transient_query_error(httpx.ReadTimeout("x")) is True
    assert main_module._is_transient_query_error(httpx.PoolTimeout("x")) is True
    assert main_module._is_transient_query_error(httpx.TimeoutException("x")) is True
    assert main_module._is_transient_query_error(asyncio.TimeoutError()) is True


def test_chat_response_includes_rerank_degraded(client, monkeypatch):
    class DegradedEngine:
        _node_postprocessors = [SimpleNamespace(degraded=True)]

        async def aquery(self, query):
            return SimpleNamespace(source_nodes=[], __str__="ok")

    monkeypatch.setattr(main_module, "CACHE", TTLCache(maxsize=10, ttl=3600))
    with patch("app.main.get_query_engine", return_value=DegradedEngine()):
        response = client.post("/chat", json={"query": "unique-degraded-q"})

    assert response.status_code == 200
    body = response.json()
    assert body["rerank_degraded"] is True


def test_chat_transient_retry_is_skipped(client, monkeypatch):
    calls = 0

    class EmptyEngine:
        async def aquery(self, query):
            nonlocal calls
            calls += 1
            raise ou.EmptyLLMResponseError("llm returned empty content")

    monkeypatch.setattr(main_module, "CACHE", TTLCache(maxsize=10, ttl=3600))
    monkeypatch.setattr(main_module, "QUERY_MAX_RETRIES", 3)
    monkeypatch.setattr(main_module, "QUERY_RETRY_BACKOFF", 0.01)
    with patch("app.main.get_query_engine", return_value=EmptyEngine()):
        response = client.post("/chat", json={"query": "unique-empty-q"})

    # Empty upstream content maps to a retryable 503 at the API boundary,
    # but the whole-pipeline retry must NOT fire for it.
    assert response.status_code == 503
    assert calls == 1


def _build_exhausted_runtime() -> ou.LLMRouterRuntime:
    config = ou.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 1,
                    "purposes": ["chat"],
                }
            ],
            "pools": {
                "chat": {
                    "deployments": ["chat-primary"],
                    "max_inflight": 1,
                    "retry_budget": 0,
                    "acquire_timeout_s": 0.05,
                }
            },
        }
    )
    return ou.LLMRouterRuntime(config)


def test_acquire_raises_capacity_error():
    assert issubclass(ou.LLMPoolExhaustedError, RuntimeError)

    runtime = _build_exhausted_runtime()
    first = runtime.acquire_sync("chat")
    with pytest.raises(ou.LLMPoolExhaustedError, match="no healthy capacity"):
        runtime.acquire_sync("chat")
    runtime.release_success_sync(first, 0.01)


@pytest.mark.asyncio
async def test_acquire_async_raises_capacity_error():
    runtime = _build_exhausted_runtime()
    first = runtime.acquire_sync("chat")
    with pytest.raises(ou.LLMPoolExhaustedError, match="no healthy capacity"):
        await runtime.acquire("chat")
    runtime.release_success_sync(first, 0.01)


def test_chat_returns_503_on_exhaustion(client, monkeypatch):
    class ExhaustedEngine:
        async def aquery(self, query):
            raise ou.LLMPoolExhaustedError(
                "llm router pool 'chat' has no healthy capacity"
            )

    monkeypatch.setattr(main_module, "QUERY_MAX_RETRIES", 1)
    with patch("app.main.get_query_engine", return_value=ExhaustedEngine()):
        response = client.post("/chat", json={"query": "x"})

    assert response.status_code == 503
    assert response.json()["detail"] == "LLM model pool temporarily exhausted; please retry"


def test_chat_lod_returns_503_on_exhaustion(client):
    with patch(
        "app.main.perform_hierarchical_search",
        new=AsyncMock(
            side_effect=ou.LLMPoolExhaustedError(
                "llm router pool 'chat' has no healthy capacity"
            )
        ),
    ):
        response = client.post("/chat/lod", json={"query": "x"})

    assert response.status_code == 503
    assert response.json()["detail"] == "LLM model pool temporarily exhausted; please retry"

def _rate_limit_error():
    import httpx as _httpx
    from openai import RateLimitError

    request = _httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return RateLimitError(
        message="rps exhausted",
        response=_httpx.Response(429, request=request, headers={"retry-after": "12"}),
        body=None,
    )


def _forbidden_error():
    import httpx as _httpx
    from openai import APIStatusError

    request = _httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return APIStatusError(
        message="Authorization failed",
        response=_httpx.Response(403, request=request),
        body=None,
    )


def _upstream_status_error(status: int, message: str):
    import httpx as _httpx
    from openai import APIStatusError

    request = _httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return APIStatusError(
        message=message,
        response=_httpx.Response(status, request=request),
        body=None,
    )


def test_chat_returns_503_with_retry_after_on_upstream_429(client):
    class RateLimitedEngine:
        async def aquery(self, query):
            raise _rate_limit_error()

    with patch("app.main.get_query_engine", return_value=RateLimitedEngine()):
        response = client.post("/chat", json={"query": "unique-429-q"})

    assert response.status_code == 503
    assert response.headers.get("retry-after") == "12"


def test_chat_returns_502_on_permanent_upstream_error(client):
    class ForbiddenEngine:
        async def aquery(self, query):
            raise _forbidden_error()

    with patch("app.main.get_query_engine", return_value=ForbiddenEngine()):
        response = client.post("/chat", json={"query": "unique-403-q"})

    assert response.status_code == 502


def test_chat_returns_502_on_non_permanent_upstream_4xx(client):
    """D24: a 404 whose message matches no permanent token is a config fault,
    not a server error, so it must map to 502 instead of a raw 500."""

    class NotFoundEngine:
        async def aquery(self, query):
            raise _upstream_status_error(404, "no such route")

    with patch("app.main.get_query_engine", return_value=NotFoundEngine()):
        response = client.post("/chat", json={"query": "unique-404-contract-q"})

    assert response.status_code == 502


def test_llm_upstream_http_exception_maps_non_permanent_4xx_to_502():
    for status in (400, 404, 422):
        mapped = main_module._llm_upstream_http_exception(
            _upstream_status_error(status, "payload rejected")
        )
        assert mapped.status_code == 502


def test_chat_lod_returns_502_on_permanent_upstream_error(client):
    with patch(
        "app.main.perform_hierarchical_search",
        new=AsyncMock(side_effect=_forbidden_error()),
    ):
        response = client.post("/chat/lod", json={"query": "unique-lod-403-q"})

    assert response.status_code == 502


def test_chat_lod_returns_503_on_upstream_timeout(client):
    import httpx as _httpx

    with patch(
        "app.main.perform_hierarchical_search",
        new=AsyncMock(side_effect=_httpx.ReadTimeout("slow upstream")),
    ):
        response = client.post("/chat/lod", json={"query": "unique-lod-timeout-q"})

    assert response.status_code == 503

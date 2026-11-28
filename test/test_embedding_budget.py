import threading

import httpx
import pytest

from app import embedding_budget
from app.embedding_budget import EmbeddingTokenCounter


def _counter() -> EmbeddingTokenCounter:
    return EmbeddingTokenCounter(
        api_base="http://embedding:8080/v1",
        api_key=None,
        timeout=5.0,
        text_prefix="",
    )


def _ok_response(tokens=(1, 2, 3)):
    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"tokens": list(tokens)}

    return _Response()


def _status_response(status_code: int):
    class _Response:
        status_code = 0
        request = httpx.Request("POST", "http://embedding:8080/tokenize")

        def raise_for_status(self):
            raise httpx.HTTPStatusError(
                f"status {status_code}",
                request=self.request,
                response=self,
            )

    _Response.status_code = status_code
    return _Response()


def _malformed_response():
    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"unexpected": "shape"}

    return _Response()


class _ScriptedPost:
    def __init__(self, outcomes):
        self.calls = 0
        self._outcomes = outcomes

    def __call__(self, *args, **kwargs):
        self.calls += 1
        outcome = self._outcomes[min(self.calls - 1, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_client_error_caches_unsupported_and_skips_later_probes(monkeypatch):
    counter = _counter()
    post = _ScriptedPost([_status_response(404), _ok_response()])
    monkeypatch.setattr(counter._client, "post", post)

    assert counter.count("first") is None
    assert counter.count("second") is None
    assert post.calls == 1
    assert counter._supported is False


def test_malformed_response_caches_unsupported_and_skips_later_probes(monkeypatch):
    counter = _counter()
    post = _ScriptedPost([_malformed_response(), _ok_response()])
    monkeypatch.setattr(counter._client, "post", post)

    assert counter.count("first") is None
    assert counter.count("second") is None
    assert post.calls == 1
    assert counter._supported is False


def test_timeout_is_not_cached_and_next_chunk_retries(monkeypatch):
    counter = _counter()
    post = _ScriptedPost([httpx.ConnectTimeout("timed out"), _ok_response()])
    monkeypatch.setattr(counter._client, "post", post)

    assert counter.count("first") is None
    assert counter._supported is None
    assert counter.count("second") == 3
    assert post.calls == 2
    assert counter._supported is True


def test_server_error_is_not_cached_and_keeps_known_support(monkeypatch):
    counter = _counter()
    post = _ScriptedPost(
        [_ok_response(tokens=(1, 2)), _status_response(503), _ok_response()]
    )
    monkeypatch.setattr(counter._client, "post", post)

    assert counter.count("warm-up") == 2
    assert counter.count("transient") is None
    assert counter._supported is True
    assert counter.count("recovered") == 3
    assert post.calls == 3


@pytest.mark.asyncio
async def test_acount_runs_blocking_probe_in_worker_thread(monkeypatch):
    counter = _counter()
    seen = {}

    def _fake_count(text):
        seen["thread"] = threading.get_ident()
        return len(text)

    monkeypatch.setattr(counter, "count", _fake_count)

    assert await counter.acount("abcd") == 4
    assert seen["thread"] != threading.get_ident()


@pytest.mark.asyncio
async def test_acount_embedding_input_tokens_delegates_to_shared_counter(monkeypatch):
    counter = _counter()
    calls = []

    def _fake_count(text):
        calls.append(text)
        return 7

    monkeypatch.setattr(counter, "count", _fake_count)
    monkeypatch.setattr(embedding_budget, "_TOKEN_COUNTER", counter)

    assert await embedding_budget.acount_embedding_input_tokens("正文") == 7
    assert calls == ["正文"]

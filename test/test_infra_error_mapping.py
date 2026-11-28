"""Terminal storage/embedding failures must map to a retryable 503.

Plan: .omo/plans/ulw-20261127-prod-audit.md (todo 18)
Evidence: .omo/evidence/ulw-20261127/task-18-dns.md
"""

from unittest.mock import AsyncMock, patch

import httpx
from llama_index.core.schema import TextNode

from app import main as main_module
from app import openai_utils as ou

DNS_ERROR_MESSAGE = "[Errno -3] Temporary failure in name resolution"
INFRA_DETAIL = "Storage or embedding backend temporarily unavailable; please retry later"


def _name_resolution_error() -> httpx.ConnectError:
    return httpx.ConnectError(DNS_ERROR_MESSAGE)


def _assert_retryable_503(response) -> None:
    assert response.status_code == 503
    assert response.json()["detail"] == INFRA_DETAIL
    # No upstream retry hint exists for a DNS/connection fault: no Retry-After.
    assert "retry-after" not in response.headers


def test_name_resolution_connect_error_is_retryable():
    """GAP-3: the 2026-11-26 DNS storm errors are retryable by classification."""
    exc = _name_resolution_error()
    assert ou._is_retryable_exception(exc) is True
    assert main_module._is_transient_infra_error(exc) is True


def test_qdrant_transport_exception_is_transient_infra_error():
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    assert (
        main_module._is_transient_infra_error(
            ResponseHandlingException(_name_resolution_error())
        )
        is True
    )
    assert (
        main_module._is_transient_infra_error(
            UnexpectedResponse(503, "Service Unavailable", b"", httpx.Headers())
        )
        is True
    )
    # Genuine application bugs stay unclassified 500s.
    assert main_module._is_transient_infra_error(ValueError("bad payload")) is False


def test_ingest_text_returns_503_on_terminal_infra_failure(client):
    with patch(
        "app.main._process_and_insert_content_deduped",
        new=AsyncMock(side_effect=_name_resolution_error()),
    ):
        response = client.post(
            "/ingest/text",
            json={"content": "unique-dns-storm-ingest-text", "filename": "dns_ingest_text.md"},
        )

    _assert_retryable_503(response)


def test_chat_returns_503_on_terminal_infra_failure(client, monkeypatch):
    class FailingRetriever:
        def __init__(self):
            self.calls = 0

        async def aretrieve(self, query_bundle):
            self.calls += 1
            raise _name_resolution_error()

    class FailingEngine:
        _node_postprocessors = []

        def __init__(self):
            self._retriever = FailingRetriever()

    engine = FailingEngine()
    monkeypatch.setattr(main_module, "QUERY_MAX_RETRIES", 3)
    monkeypatch.setattr(main_module, "QUERY_RETRY_BACKOFF", 0)
    with patch("app.main.get_query_engine", return_value=engine):
        response = client.post(
            "/chat",
            json={"query": "unique-dns-storm-chat", "skip_generation": True},
        )

    _assert_retryable_503(response)
    assert engine._retriever.calls == 3


def test_chat_lod_returns_503_on_terminal_infra_failure(client):
    with patch(
        "app.main.perform_hierarchical_search",
        new=AsyncMock(side_effect=_name_resolution_error()),
    ):
        response = client.post(
            "/chat/lod", json={"query": "unique-dns-storm-lod"}
        )

    _assert_retryable_503(response)


def test_grounding_returns_503_on_terminal_infra_failure(client):
    with patch(
        "app.main.run_grounding_query",
        new=AsyncMock(side_effect=_name_resolution_error()),
    ):
        response = client.post(
            "/grounding/query",
            json={
                "document": {"doc_hash": "dns-storm-doc"},
                "candidates": [{"name": "立讯精密"}],
                "skip_rerank": True,
            },
        )

    _assert_retryable_503(response)


def test_insert_retry_is_bounded_then_maps_to_503(client, monkeypatch):
    """INGEST_INSERT_MAX_RETRIES bounds retries; exhaustion surfaces 503."""
    insert_mock = AsyncMock(side_effect=_name_resolution_error())
    monkeypatch.setattr(main_module, "INSERT_MAX_RETRIES", 3)
    monkeypatch.setattr(main_module, "INSERT_RETRY_BACKOFF", 0)
    with (
        patch("app.main.adoc_exists", new=AsyncMock(return_value=False)),
        patch(
            "app.main.process_file",
            new=AsyncMock(return_value=[TextNode(text="chunk")]),
        ),
        patch("app.main.insert_nodes", new=insert_mock),
    ):
        response = client.post(
            "/ingest/text",
            json={
                "content": "unique-dns-storm-bounded-retry",
                "filename": "dns_bounded_retry.md",
            },
        )

    _assert_retryable_503(response)
    assert insert_mock.await_count == 3

import logging
import re
from unittest.mock import AsyncMock, patch

import pytest

from app.models import (
    GroundingDocumentInfo,
    GroundingResponse,
    GroundingResult,
    LLMAnalysis,
)

_KV = re.compile(r"(\w+)=(\S+)")


@pytest.fixture(autouse=True)
def _capture_app_logs(caplog):
    """app.* loggers do not propagate (loguru intercept); attach caplog directly."""
    app_logger = logging.getLogger("app.main")
    app_logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)


def _kv(message: str) -> dict[str, str]:
    return dict(_KV.findall(message))


def _records_with(caplog, needle: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


def _patch_ingest_backends():
    return (
        patch("app.main.adoc_exists", new=AsyncMock(return_value=False)),
        patch("app.main.insert_nodes", new=AsyncMock()),
        patch(
            "app.ingest.analyze_document",
            new=AsyncMock(return_value=LLMAnalysis(summary="s", keywords=["k"])),
        ),
        patch(
            "app.ingest.acount_embedding_input_tokens",
            new=AsyncMock(return_value=None),
        ),
    )


def _assert_ingest_timing_line(caplog, *, filename: str, scope: str) -> dict[str, str]:
    messages = _records_with(caplog, "Ingest stage timings")
    assert len(messages) == 1, messages
    fields = _kv(messages[0])
    assert fields["file"] == filename
    assert fields["scope"] == scope
    assert fields["status"] == "ok"
    assert int(fields["chunks"]) >= 1
    assert fields["pipeline_version_reused"] == "False"
    for key in ("total_ms", "lookup_ms", "process_ms", "insert_ms"):
        assert float(fields[key]) >= 0.0, (key, fields)
    return fields


def test_ingest_text_emits_one_stage_timing_line(client, caplog):
    content = "立讯精密进入光模块市场。\n\n## 相关标的\n- 仕佳光子\n"
    p1, p2, p3, p4 = _patch_ingest_backends()
    with p1, p2, p3, p4:
        response = client.post(
            "/ingest/text",
            json={"content": content, "filename": "timed.md", "scope": "reports/x"},
        )

    assert response.status_code == 200, response.text
    _assert_ingest_timing_line(caplog, filename="timed.md", scope="reports/x")
    # Privacy: the ingest log line must not echo document content.
    assert all("立讯精密" not in r.getMessage() for r in caplog.records)


def test_ingest_file_emits_one_stage_timing_line(client, caplog):
    p1, p2, p3, p4 = _patch_ingest_backends()
    with p1, p2, p3, p4:
        response = client.post(
            "/ingest",
            files={"file": ("upload.md", b"# title\n\nbody text\n", "text/markdown")},
        )

    assert response.status_code == 200, response.text
    _assert_ingest_timing_line(caplog, filename="upload.md", scope="None")


def test_ingest_batch_emits_one_line_per_file(client, caplog):
    p1, p2, p3, p4 = _patch_ingest_backends()
    with p1, p2, p3, p4:
        response = client.post(
            "/ingest/batch",
            files=[
                ("files", ("a.md", b"# a\n\nbody a\n", "text/markdown")),
                ("files", ("b.md", b"# b\n\nbody b\n", "text/markdown")),
            ],
        )

    assert response.status_code == 200, response.text
    messages = _records_with(caplog, "Ingest stage timings")
    assert len(messages) == 2, messages
    files = sorted(_kv(message)["file"] for message in messages)
    assert files == ["a.md", "b.md"]
    for message in messages:
        fields = _kv(message)
        assert fields["source"] == "batch"
        assert float(fields["total_ms"]) >= 0.0


def _grounding_response() -> GroundingResponse:
    return GroundingResponse(
        document=GroundingDocumentInfo(filename="secret-doc.md", doc_hash="dh"),
        candidate_results=[
            GroundingResult(
                name="机密候选甲",
                relevance_tier="body_grounded",
                source_zone="body",
                source_reason="",
                candidate_brief="",
            ),
            GroundingResult(
                name="机密候选乙",
                relevance_tier="list_only",
                source_zone="appendix_list",
                source_reason="",
                candidate_brief="",
            ),
        ],
    )


def test_grounding_logs_tier_distribution_without_content(client, caplog):
    request = {
        "document": {"doc_hash": "dh"},
        "candidates": [{"name": "机密候选甲"}, {"name": "机密候选乙"}],
        "skip_rerank": True,
    }
    with patch(
        "app.main.run_grounding_query",
        new=AsyncMock(return_value=_grounding_response()),
    ):
        response = client.post("/grounding/query", json=request)

    assert response.status_code == 200, response.text
    messages = _records_with(caplog, "Grounding request")
    assert len(messages) == 1, messages
    fields = _kv(messages[0])
    assert fields["doc_hash"] == "dh"
    assert fields["candidates"] == "2"
    assert fields["body_grounded"] == "1"
    assert fields["list_only"] == "1"
    assert fields["relation_grounded"] == "0"
    assert fields["not_found"] == "0"
    assert float(fields["total_ms"]) >= 0.0

    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "机密候选甲" not in joined
    assert "机密候选乙" not in joined


def test_grounding_failure_does_not_emit_success_line(client, caplog):
    request = {
        "document": {"doc_hash": "dh"},
        "candidates": [{"name": "机密候选甲"}],
        "skip_rerank": True,
    }
    with patch(
        "app.main.run_grounding_query",
        new=AsyncMock(side_effect=ValueError("too many candidates; max is 1")),
    ):
        response = client.post("/grounding/query", json=request)

    assert response.status_code == 400
    assert _records_with(caplog, "Grounding request") == []

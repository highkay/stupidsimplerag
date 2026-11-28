"""Production grounding regression fixtures.

Each fixture is a read-only dump of real chunk payloads from the production
collection (see scripts/refresh_regression_fixtures.py). The tests feed those
chunks through the same grounding path as /grounding/query and pin the tier
regression set from issue.md.

The 93655b54 document is the stale-label case: every chunk is stored as
appendix_list even though the content is a body-level issuer cover page. The
body-override rule must still return body_grounded.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app import core as core_mod
from app.core import run_grounding_query
from app.models import GroundingRequest

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "grounding_regression"

EXPECTED_TIERS = {
    "SSE_600636_20260506_f9133486.md": ("国新文化", "body_grounded"),
    "SZSE_300279_20260506_bb0e93fd.md": ("和晶科技", "body_grounded"),
    "SSE_603061_20260506_a13f2430.md": ("金海通", "body_grounded"),
    "SSE_600636_20260506_93655b54.md": ("国新文化", "body_grounded"),
    "SZSE_300298_20260506_3a9d0ee0.md": ("三诺生物", "body_grounded"),
    "SZSE_000680_20260506_1c4b0ba8.md": ("山推股份", "relation_grounded"),
}

TELEGRAM_FIXTURE = "TELEGRAM_UNK_20260505_66218c23.md"


def _load_fixture(filename: str) -> dict:
    path = FIXTURE_DIR / f"{filename}.json"
    assert path.exists(), f"missing regression fixture: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _fixture_points(fixture: dict) -> list[SimpleNamespace]:
    if fixture.get("absent"):
        return []
    points = []
    for order, chunk in enumerate(fixture["chunks"]):
        payload = {
            "filename": fixture["filename"],
            "date": fixture.get("date"),
            "doc_hash": fixture.get("doc_hash"),
            "doc_summary": fixture.get("doc_summary") or "",
            "original_text": chunk["original_text"],
            "section_type": chunk["section_type"],
            "is_list_zone": chunk["is_list_zone"],
            "heading_path": chunk["heading_path"],
            "chunk_index": chunk["chunk_index"],
            "section_order": order,
            "block_index": order,
        }
        if fixture.get("scope"):
            payload["scope"] = fixture["scope"]
        points.append(SimpleNamespace(payload=payload))
    return points


class _WorkingReranker:
    """Deterministic stand-in for the rerank gateway (no network, no sleep)."""

    def __init__(self, *args, **kwargs):
        pass

    @property
    def degraded(self) -> bool:
        return False

    async def apostprocess_nodes(self, nodes, query_bundle):
        for index, node in enumerate(nodes):
            node.score = float(len(nodes) - index)
        return list(nodes)


class _FailingReranker(_WorkingReranker):
    @property
    def degraded(self) -> bool:
        return False

    async def apostprocess_nodes(self, nodes, query_bundle):
        raise RuntimeError("rerank gateway unavailable")


def _request(fixture: dict, candidate: str, *, skip_rerank: bool) -> GroundingRequest:
    selector = {"filename": fixture["filename"]}
    if fixture.get("scope"):
        selector["scope"] = fixture["scope"]
    return GroundingRequest.model_validate(
        {
            "document": selector,
            "candidates": [{"name": candidate, "candidate_type": "stock"}],
            "skip_rerank": skip_rerank,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_rerank", [True, False], ids=["no_rerank", "rerank"])
@pytest.mark.parametrize(
    "filename,expected",
    EXPECTED_TIERS.items(),
    ids=EXPECTED_TIERS.keys(),
)
async def test_regression_fixture_tiers(filename, expected, skip_rerank, monkeypatch):
    candidate, expected_tier = expected
    fixture = _load_fixture(filename)
    points = _fixture_points(fixture)
    assert points, f"fixture {filename} has no chunks"

    monkeypatch.setattr(core_mod, "APIReranker", _WorkingReranker)
    with patch(
        "app.core._scroll_points_by_filter", new=AsyncMock(return_value=points)
    ):
        response = await run_grounding_query(
            _request(fixture, candidate, skip_rerank=skip_rerank)
        )

    assert response.rerank_degraded is False
    result = response.candidate_results[0]
    assert result.relevance_tier == expected_tier, (
        f"{filename} {candidate}: expected {expected_tier}, got "
        f"{result.relevance_tier} (source_zone={result.source_zone}, "
        f"body={result.body_hit_count}, list={result.list_hit_count})"
    )
    if expected_tier == "body_grounded":
        assert result.source_zone == "body"
        assert result.body_hit_count >= 1
    else:
        assert result.source_zone == "body"


@pytest.mark.asyncio
async def test_regression_stale_label_doc_is_rescued_by_body_override():
    """93655b54 stores appendix_list on all 12 chunks; the cover/prose content
    is body-level and the candidate is the main issuer."""
    filename = "SSE_600636_20260506_93655b54.md"
    fixture = _load_fixture(filename)
    assert {chunk["section_type"] for chunk in fixture["chunks"]} == {"appendix_list"}

    with patch(
        "app.core._scroll_points_by_filter",
        new=AsyncMock(return_value=_fixture_points(fixture)),
    ):
        response = await run_grounding_query(
            _request(fixture, "国新文化", skip_rerank=True)
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "body_grounded"
    assert result.body_hit_count >= 2
    assert result.excerpts
    assert result.excerpts[0].section_type == "body"


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_rerank", [True, False], ids=["no_rerank", "rerank"])
async def test_regression_rerank_failure_keeps_tier_and_flags_degraded(
    skip_rerank, monkeypatch
):
    filename = "SSE_600636_20260506_f9133486.md"
    fixture = _load_fixture(filename)
    monkeypatch.setattr(core_mod, "APIReranker", _FailingReranker)

    with patch(
        "app.core._scroll_points_by_filter",
        new=AsyncMock(return_value=_fixture_points(fixture)),
    ):
        response = await run_grounding_query(
            _request(fixture, "国新文化", skip_rerank=skip_rerank)
        )

    assert response.candidate_results[0].relevance_tier == "body_grounded"
    assert response.rerank_degraded is (not skip_rerank)


@pytest.mark.asyncio
async def test_regression_absent_fixture_raises_document_not_found():
    fixture = _load_fixture(TELEGRAM_FIXTURE)
    assert fixture["absent"] is True
    assert fixture["filename"] == TELEGRAM_FIXTURE

    with patch(
        "app.core._scroll_points_by_filter", new=AsyncMock(return_value=[])
    ):
        with pytest.raises(LookupError, match="document not found"):
            await run_grounding_query(
                _request(fixture, "立讯精密", skip_rerank=True)
            )

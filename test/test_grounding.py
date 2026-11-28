import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app import core as core_mod
from app.core import run_grounding_query
from app.ingest import PIPELINE_VERSION, process_file
from app.models import GroundingRequest, GroundingResult, LLMAnalysis


def _make_point(
    *,
    filename: str,
    content: str,
    doc_hash: str = "doc-hash",
    scope: str | None = "reports/grounding/2026",
    date: str = "2026-05-06",
    summary: str = "本文聚焦AI光模块产业链变化，并在文末附带相关标的名单。",
    metadata_overrides: dict | None = None,
):
    metadata = {
        "filename": filename,
        "date": date,
        "date_numeric": int(date.replace("-", "")),
        "doc_hash": doc_hash,
        "doc_summary": summary,
        "keywords": "立讯精密,仕佳光子,天孚通信,光模块",
        "keyword_list": ["立讯精密", "仕佳光子", "天孚通信", "光模块"],
        "original_text": content,
    }
    if metadata_overrides:
        metadata.update(metadata_overrides)
    if scope:
        metadata["scope"] = scope
    node_payload = {
        "class_name": "TextNode",
        "metadata": metadata,
        "text": f"Date: {date}\nSummary: {summary}\nKey Data: \nTags: 立讯精密,仕佳光子\n---\n{content}",
    }
    return SimpleNamespace(
        payload={
            **metadata,
            "_node_type": "TextNode",
            "_node_content": json.dumps(node_payload, ensure_ascii=False),
        }
    )


@pytest.mark.asyncio
async def test_grounding_query_returns_body_and_list_only():
    content = """# AI光模块行业跟踪

立讯精密正在进入光模块市场，并讨论其对现有龙头格局的竞争影响。

## 相关标的
- 仕佳光子
- 天孚通信
"""
    point = _make_point(filename="ai_optical.md", content=content)
    request = GroundingRequest.model_validate(
        {
            "document": {"doc_hash": "doc-hash"},
            "candidates": [
                {"identifier": "002475.SZ", "name": "立讯精密", "aliases": ["立讯"], "candidate_type": "stock"},
                {"identifier": "688313.SH", "name": "仕佳光子", "candidate_type": "stock"},
            ],
            "skip_rerank": True,
        }
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(request)

    assert response.document.filename == "ai_optical.md"
    assert response.document.doc_hash == "doc-hash"
    assert response.document.summary.startswith("本文聚焦AI光模块产业链")
    assert response.candidate_results[0].relevance_tier == "body_grounded"
    assert response.candidate_results[0].source_zone == "body"
    assert response.candidate_results[0].body_hit_count >= 1
    assert response.candidate_results[1].relevance_tier == "list_only"
    assert response.candidate_results[1].source_zone == "appendix_list"
    assert response.candidate_results[1].list_hit_count >= 1


@pytest.mark.asyncio
async def test_grounding_doc_hash_and_filename_scope_match():
    content = """产业链梳理

中际旭创在正文中被提及，但更多体现为供应链受益关系。
"""
    point = _make_point(
        filename="supply_chain.md",
        content=content,
        doc_hash="same-doc",
        scope="reports/a",
        summary="本文主要梳理光模块供应链中的受益与风险映射。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        by_hash = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "same-doc"},
                    "scope": "reports/a",
                    "candidates": [{"name": "中际旭创", "aliases": ["旭创"], "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )
        by_name = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"filename": "supply_chain.md", "scope": "reports/a"},
                    "candidates": [{"name": "中际旭创", "aliases": ["旭创"], "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    assert by_hash.model_dump() == by_name.model_dump()


@pytest.mark.asyncio
async def test_grounding_returns_not_found_for_missing_candidate():
    point = _make_point(
        filename="policy.md",
        content="这篇文档讨论行业政策与需求，不包含具体公司名称。",
        doc_hash="missing-doc",
        scope=None,
        summary="本文讨论行业政策与需求变化。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "missing-doc"},
                    "candidates": [{"name": "立讯精密", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "not_found"
    assert result.source_zone == "not_found"
    assert result.excerpts == []


@pytest.mark.asyncio
async def test_grounding_infers_stock_short_name_when_context_supports_it():
    point = _make_point(
        filename="regional_banks.md",
        content=(
            "区域银行配置价值提升，重点推荐宁波、北京、上海、成都、长沙、苏州，"
            "同时继续看好高股息大中型银行。"
        ),
        doc_hash="regional-bank-doc",
        scope=None,
        summary="本文讨论区域银行配置价值与推荐方向。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "regional-bank-doc"},
                    "candidates": [{"name": "宁波银行", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "relation_grounded"
    assert result.source_zone == "body"
    assert "简称/短称" in result.source_reason
    assert result.excerpts


@pytest.mark.asyncio
async def test_grounding_does_not_use_generated_stock_short_name_without_context():
    point = _make_point(
        filename="ningbo_macro.md",
        content="宁波地区制造业投资保持增长，外贸景气度继续改善。",
        doc_hash="ningbo-macro-doc",
        scope=None,
        summary="本文讨论宁波地区宏观经济。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "ningbo-macro-doc"},
                    "candidates": [{"name": "宁波银行", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "not_found"
    assert result.source_zone == "not_found"


@pytest.mark.asyncio
async def test_grounding_list_only_true_appendix_keeps_list_tier():
    """A genuine stock list (names only, no prose) must stay list_only."""
    point = _make_point(
        filename="true_list.md",
        content="## 相关标的\n- 仕佳光子\n- 天孚通信\n- 剑桥科技",
        doc_hash="true-list-doc",
        scope=None,
        summary="文末附带相关标的名单。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "true-list-doc"},
                    "candidates": [{"name": "仕佳光子", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "list_only"
    assert result.source_zone == "appendix_list"
    assert result.excerpts[0].section_type == "appendix_list"
    assert result.body_hit_count == 0
    assert result.list_hit_count >= 1


@pytest.mark.asyncio
async def test_grounding_body_override_rescues_stale_appendix_label():
    content = """<<<< FILE_START: 276654 >>>>
---
## 附件内容（自动转换）
证券代码：600636
证券简称：*ST 国化

国新文化控股股份有限公司
关于以集中竞价交易方式回购股份的回购报告书

特别风险提示：
1、因回购比例有限，可能短期内即达到回购上限：国新文化控股股份有限公司本次回购比例不低于公司股本5%（含）且不超过10%（含）。
2、存在因股票价格持续超出回购价格上限而导致本次回购计划无法顺利实施的风险。
"""
    point = _make_point(
        filename="issuer_report.md",
        content=content,
        doc_hash="issuer-doc",
        summary="国新文化回购股份报告，正文围绕回购比例、金额和实施风险展开。",
        metadata_overrides={
            "section_type": "appendix_list",
            "heading_path": "附件内容（自动转换）",
            "is_list_zone": True,
            "is_qa_zone": False,
            "section_order": 0,
            "block_index": 0,
            "chunk_index": 0,
        },
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "issuer-doc"},
                    "candidates": [{"name": "国新文化", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    # Stale ingest label says appendix_list, but the chunk content is a
    # body-level issuer cover page. The tier-level override must rescue it
    # while the block-level label trust stays in _chunk_to_blocks.
    assert result.relevance_tier == "body_grounded"
    assert result.source_zone == "body"
    assert result.body_hit_count >= 2
    assert result.excerpts
    assert all(excerpt.section_type == "body" for excerpt in result.excerpts)


@pytest.mark.asyncio
async def test_grounding_keeps_same_tier_across_pdf_line_break_variants():
    compact = """## 附件内容（自动转换）
国新文化控股股份有限公司关于第十一届董事会第十二次会议决议公告

国新文化控股股份有限公司董事会审议通过回购股份议案，并提示股价交易风险与实施风险。"""
    broken = """## 附件内容（自动转换）
国新文化控股股份有限公司
关于第十一届董事会第十二次会议决议公告

国新文化控股股份有限公司
董事会审议通过回购股份议案，
并提示股价交易风险与实施风险。"""

    with patch(
        "app.core._scroll_points_by_filter",
        new=AsyncMock(
            side_effect=[
                [_make_point(filename="compact.md", content=compact, doc_hash="same-family")],
                [_make_point(filename="broken.md", content=broken, doc_hash="same-family-2")],
            ]
        ),
    ):
        compact_resp = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"filename": "compact.md"},
                    "candidates": [{"name": "国新文化", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )
        broken_resp = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"filename": "broken.md"},
                    "candidates": [{"name": "国新文化", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    assert compact_resp.candidate_results[0].relevance_tier == "body_grounded"
    assert broken_resp.candidate_results[0].relevance_tier == "body_grounded"


@pytest.mark.asyncio
async def test_grounding_preserves_semicolon_appendix_lists():
    content = """## 相关标的
立讯精密；仕佳光子；天孚通信"""
    point = _make_point(
        filename="appendix_semicolon.md",
        content=content,
        doc_hash="semicolon-doc",
        summary="文末附带相关标的名单。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "semicolon-doc"},
                    "candidates": [{"name": "仕佳光子", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "list_only"
    assert result.source_zone == "appendix_list"


@pytest.mark.asyncio
async def test_grounding_rejects_too_many_candidates(monkeypatch):
    """AR-06: candidates beyond GROUNDING_MAX_CANDIDATES must raise ValueError
    (mapped to 400 by the endpoint) before any document lookup."""
    monkeypatch.setattr(core_mod, "GROUNDING_MAX_CANDIDATES", 2)
    request = GroundingRequest.model_validate(
        {
            "document": {"doc_hash": "doc-hash"},
            "candidates": [
                {"name": f"c{i}", "candidate_type": "stock"} for i in range(3)
            ],
        }
    )

    with pytest.raises(ValueError, match="too many candidates; max is 2"):
        await run_grounding_query(request)


@pytest.mark.asyncio
async def test_grounding_body_hit_count_dedupes_repeated_mentions():
    """The same mention duplicated across chunks counts once, not once per
    labeled block. A single distinct mention stays relation_grounded."""
    body_point = _make_point(
        filename="duplicate_mention.md",
        content="立讯精密发布公告。",
        doc_hash="duplicate-doc",
        scope=None,
        summary="立讯精密公告。",
        metadata_overrides={"section_type": "body", "chunk_index": 0, "block_index": 0},
    )
    title_point = _make_point(
        filename="duplicate_mention.md",
        content="立讯精密发布公告。",
        doc_hash="duplicate-doc",
        scope=None,
        summary="立讯精密公告。",
        metadata_overrides={"section_type": "title", "chunk_index": 1, "block_index": 1},
    )

    with patch(
        "app.core._scroll_points_by_filter",
        new=AsyncMock(return_value=[body_point, title_point]),
    ):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "duplicate-doc"},
                    "candidates": [{"name": "立讯精密", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.body_hit_count == 1
    assert result.relevance_tier == "relation_grounded"


@pytest.mark.asyncio
async def test_grounding_heading_block_gets_title_weight_in_excerpt_ranking():
    plain = _make_point(
        filename="weighted.md",
        content="国新文化发布回购公告。",
        doc_hash="weighted-doc",
        scope=None,
        summary="国新文化回购。",
        metadata_overrides={"section_type": "body", "chunk_index": 0, "block_index": 0},
    )
    heading = _make_point(
        filename="weighted.md",
        content="# 回购方案\n国新文化发布回购公告。",
        doc_hash="weighted-doc",
        scope=None,
        summary="国新文化回购。",
        metadata_overrides={
            "section_type": "body",
            "heading_path": "回购方案",
            "chunk_index": 1,
            "block_index": 1,
        },
    )

    with patch(
        "app.core._scroll_points_by_filter", new=AsyncMock(return_value=[plain, heading])
    ):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "weighted-doc"},
                    "candidates": [{"name": "国新文化", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert "回购方案" in result.excerpts[0].text
    assert result.body_hit_count == 2


@pytest.mark.asyncio
async def test_grounding_is_alias_hit_only_for_generated_short_aliases():
    explicit = _make_point(
        filename="explicit_alias.md",
        content="国化发布回购公告。",
        doc_hash="explicit-alias-doc",
        scope=None,
        summary="国化回购。",
    )
    generated = _make_point(
        filename="generated_alias.md",
        content="重点推荐宁波区域银行配置机会。",
        doc_hash="generated-alias-doc",
        scope=None,
        summary="区域银行配置。",
    )

    with patch(
        "app.core._scroll_points_by_filter",
        new=AsyncMock(side_effect=[[explicit], [generated]]),
    ):
        explicit_response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "explicit-alias-doc"},
                    "candidates": [
                        {"name": "国新文化", "aliases": ["国化"], "candidate_type": "stock"}
                    ],
                    "skip_rerank": True,
                }
            )
        )
        generated_response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "generated-alias-doc"},
                    "candidates": [{"name": "宁波银行", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    assert explicit_response.candidate_results[0].excerpts[0].is_alias_hit is False
    assert generated_response.candidate_results[0].excerpts[0].is_alias_hit is True
    assert generated_response.candidate_results[0].relevance_tier == "relation_grounded"


@pytest.mark.asyncio
async def test_grounding_generic_business_words_do_not_upgrade_tier():
    """风险/客户/订单 are too common to prove a relation; after pruning they
    must not turn a single explicit body mention into body_grounded."""
    point = _make_point(
        filename="generic_words.md",
        content="立讯精密公告提示客户订单与风险情况。",
        doc_hash="generic-doc",
        scope=None,
        summary="立讯精密公告。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "generic-doc"},
                    "candidates": [{"name": "立讯精密", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "relation_grounded"
    assert "风险" not in core_mod.RELATION_KEYWORDS
    assert "客户" not in core_mod.RELATION_KEYWORDS
    assert "订单" not in core_mod.RELATION_KEYWORDS


@pytest.mark.asyncio
async def test_grounding_generated_alias_requires_context_in_appendix():
    point = _make_point(
        filename="appendix_short_names.md",
        content="## 相关标的\n宁波、北京、上海",
        doc_hash="appendix-short-doc",
        scope=None,
        summary="区域银行名单。",
    )

    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "appendix-short-doc"},
                    "candidates": [{"name": "宁波银行", "candidate_type": "stock"}],
                    "skip_rerank": True,
                }
            )
        )

    result = response.candidate_results[0]
    assert result.relevance_tier == "not_found"
    assert result.source_zone == "not_found"


@pytest.mark.asyncio
async def test_grounding_rerank_degraded_surfaces_on_response(monkeypatch):
    point = _make_point(
        filename="degraded.md",
        content="国新文化发布回购公告，提示竞争与供应链变化。\n\n国新文化董事会审议通过回购议案。",
        doc_hash="degraded-doc",
        scope=None,
        summary="国新文化回购。",
    )

    class FailingReranker:
        def __init__(self, *args, **kwargs):
            pass

        @property
        def degraded(self):
            return False

        async def apostprocess_nodes(self, nodes, query_bundle):
            raise RuntimeError("rerank gateway down")

    monkeypatch.setattr(core_mod, "APIReranker", FailingReranker)
    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "degraded-doc"},
                    "candidates": [{"name": "国新文化", "candidate_type": "stock"}],
                    "skip_rerank": False,
                }
            )
        )

    assert response.rerank_degraded is True
    assert response.candidate_results[0].relevance_tier == "body_grounded"


@pytest.mark.asyncio
async def test_grounding_rerank_success_keeps_degraded_false(monkeypatch):
    point = _make_point(
        filename="rerank_ok.md",
        content="国新文化发布回购公告，提示竞争与供应链变化。\n\n国新文化董事会审议通过回购议案。",
        doc_hash="rerank-ok-doc",
        scope=None,
        summary="国新文化回购。",
    )

    class WorkingReranker:
        def __init__(self, *args, **kwargs):
            pass

        @property
        def degraded(self):
            return False

        async def apostprocess_nodes(self, nodes, query_bundle):
            return list(nodes)

    monkeypatch.setattr(core_mod, "APIReranker", WorkingReranker)
    with patch("app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])):
        response = await run_grounding_query(
            GroundingRequest.model_validate(
                {
                    "document": {"doc_hash": "rerank-ok-doc"},
                    "candidates": [{"name": "国新文化", "candidate_type": "stock"}],
                    "skip_rerank": False,
                }
            )
        )

    assert response.rerank_degraded is False
    assert response.candidate_results[0].relevance_tier == "body_grounded"


def test_grounding_response_rerank_degraded_defaults_false():
    from app.models import GroundingDocumentInfo, GroundingResponse

    response = GroundingResponse(
        document=GroundingDocumentInfo(filename="x.md"), candidate_results=[]
    )

    assert response.rerank_degraded is False
    assert response.model_dump()["rerank_degraded"] is False


@pytest.mark.asyncio
async def test_grounding_parallelizes_and_preserves_candidate_order(monkeypatch):
    """AR-06: candidates run concurrently under a semaphore, and result order
    must match input candidate order (gather semantics)."""
    point = _make_point(filename="order.md", content="正文内容。")
    finished = []

    async def fake_ground(candidate, blocks, doc_summary, *, max_excerpts, skip_rerank):
        await asyncio.sleep(0.05)
        finished.append(candidate.name)
        return GroundingResult(
            identifier=candidate.identifier,
            name=candidate.name,
            relevance_tier="not_found",
            source_zone="not_found",
            source_reason="",
            candidate_brief="",
        )

    request = GroundingRequest.model_validate(
        {
            "document": {"doc_hash": "doc-hash"},
            "candidates": [
                {"name": f"c{i}", "candidate_type": "stock"} for i in range(6)
            ],
            "skip_rerank": True,
        }
    )
    monkeypatch.setattr(core_mod, "GROUNDING_CONCURRENCY", 3)

    with patch(
        "app.core._scroll_points_by_filter", new=AsyncMock(return_value=[point])
    ), patch("app.core._ground_single_candidate", new=fake_ground):
        start = time.perf_counter()
        response = await run_grounding_query(request)
        elapsed = time.perf_counter() - start

    assert [r.name for r in response.candidate_results] == [f"c{i}" for i in range(6)]
    # 6 candidates x 0.05s each; concurrency 3 => ~0.10s. Sequential would be ~0.30s.
    assert elapsed < 0.25


def test_grounding_route_returns_404_for_missing_document(client):
    with patch("app.main.run_grounding_query", new=AsyncMock(side_effect=LookupError("document not found"))):
        response = client.post(
            "/grounding/query",
            json={
                "document": {"doc_hash": "missing"},
                "candidates": [{"name": "立讯精密", "candidate_type": "stock"}],
            },
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "document not found"


@pytest.mark.asyncio
async def test_process_file_adds_grounding_metadata():
    with patch(
        "app.ingest.analyze_document",
        new=AsyncMock(
            return_value=LLMAnalysis(
                summary="本文分析AI光模块行业，并给出相关标的名单。",
                table_narrative="",
                keywords=["立讯精密", "仕佳光子"],
            )
        ),
    ):
        nodes = await process_file(
            "grounding.md",
            "# 标题\n\n立讯精密正在进入光模块市场。\n\n## 相关标的\n- 仕佳光子\n",
            ingest_date="2026-05-06",
            doc_hash="grounding-hash",
            scope="reports/grounding",
        )

    assert nodes
    assert all(
        node.metadata["pipeline_version"] == PIPELINE_VERSION for node in nodes
    )
    title_nodes = [node for node in nodes if node.metadata["section_type"] == "title"]
    body_nodes = [node for node in nodes if node.metadata["section_type"] == "body"]
    assert title_nodes
    assert body_nodes
    metadata = body_nodes[0].metadata
    assert metadata["doc_summary"].startswith("本文分析AI光模块行业")
    assert "chunk_index" in metadata
    assert "is_list_zone" in metadata
    assert metadata["is_list_zone"] is False

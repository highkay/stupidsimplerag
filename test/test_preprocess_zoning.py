"""Zoning heuristics for converted Chinese announcement documents.

These tests pin shapes observed in production PDF-to-markdown chunks:
cover pages, clause blocks, mixed table/prose blocks, real appendix lists,
and the ingest -> query contract that stored zoning labels are trusted.
"""

from unittest.mock import AsyncMock, patch

import pytest

from app.core import _GroundingChunk, _chunk_to_blocks
from app.ingest import process_file
from app.models import LLMAnalysis
from app.preprocess import classify_document_block, split_document_blocks


COVER_PAGE = (
    "证券代码：600636\n"
    "证券简称：*ST 国化\n"
    "国新文化控股股份有限公司\n"
    "关于以集中竞价交易方式回购股份的回购报告书"
)

CLAUSE_BLOCK = (
    "1、回购目的：维护公司价值；\n"
    "2、回购方式：集中竞价；\n"
    "3、回购期限：十二个月；"
)

MIXED_TABLE = (
    "| 项目 | 金额 |\n"
    "| 回购金额 | 5000万元 |\n"
    "本次回购资金来源为公司自有资金，不会对经营产生重大影响。"
)

WHOLE_TABLE = (
    "| 项目 | 金额 |\n"
    "| --- | --- |\n"
    "| 回购金额 | 5000万元 |"
)

TRUE_APPENDIX_LIST = "## 相关标的\n立讯精密、仕佳光子、天孚通信、剑桥科技"

DOT_BULLETS = (
    "● 立讯精密在光模块产业链中的相关业务布局情况说明\n"
    "● 仕佳光子与光模块产业链相关的业务布局情况说明\n"
    "● 天孚通信在光模块产业链的相关业务布局情况说明"
)


def _make_chunk(original_text: str, metadata: dict) -> _GroundingChunk:
    return _GroundingChunk(
        filename="chunk.md",
        scope=None,
        doc_hash="chunk-doc-hash",
        date="2026-05-06",
        metadata=dict(metadata),
        full_text=f"Date: 2026-05-06\n---\n{original_text}",
        original_text=original_text,
        order_key=(0, 0),
    )


def test_cover_page_short_label_lines_classify_as_body():
    assert classify_document_block(COVER_PAGE) == ("body", False, False)


def test_clause_lines_ending_with_semicolon_or_colon_classify_as_body():
    section_type, is_list_zone, _ = classify_document_block(CLAUSE_BLOCK)

    assert section_type == "body"
    assert is_list_zone is False


def test_mixed_table_and_prose_block_classifies_as_body():
    assert classify_document_block(MIXED_TABLE)[0] == "body"


def test_whole_table_block_classifies_as_appendix_table():
    assert classify_document_block(WHOLE_TABLE)[0] == "appendix_table"


def test_appendix_hint_named_list_stays_appendix_list():
    assert (
        classify_document_block(TRUE_APPENDIX_LIST, heading_path="相关标的")[0]
        == "appendix_list"
    )
    blocks = split_document_blocks(TRUE_APPENDIX_LIST)
    assert blocks[-1].section_type == "appendix_list"


def test_dot_bullet_lines_classify_as_appendix_list():
    assert classify_document_block(DOT_BULLETS)[0] == "appendix_list"


def test_unspaced_dot_bullet_lines_classify_as_body():
    """Production previews show both "●回购..." (no space after ●) and
    "● 回购..." shapes. The unspaced shape is a known heuristic gap and must
    stay body so the body-override can still see issuer content."""
    spaced = (
        "● 回购股份资金来源：本次回购的资金来源为公司自有资金\n"
        "● 回购股份用途：维护公司价值及股东权益\n"
        "● 回购股份价格：本次回购股票价格上限为4.60 元/股"
    )
    unspaced = spaced.replace("● ", "●")

    assert classify_document_block(spaced)[0] == "appendix_list"
    assert classify_document_block(unspaced)[0] == "body"


def test_appendix_hint_only_affects_blocks_after_hint_line():
    blocks = split_document_blocks(
        COVER_PAGE + "\n\n相关标的\n立讯精密、仕佳光子、天孚通信"
    )

    assert [block.section_type for block in blocks] == ["body", "appendix_list"]


def test_appendix_hint_does_not_relabel_preceding_prose_block():
    blocks = split_document_blocks(
        "公司经营稳健，订单增长。\n\n相关标的\n立讯精密、仕佳光子、天孚通信"
    )

    assert blocks[0].section_type == "body"
    assert blocks[0].is_list_zone is False
    assert blocks[1].section_type == "appendix_list"


def test_chunk_to_blocks_trusts_stored_body_label():
    chunk = _make_chunk(
        "立讯精密、仕佳光子、天孚通信、剑桥科技",
        {"section_type": "body", "is_list_zone": False},
    )

    blocks = _chunk_to_blocks([chunk])

    assert blocks
    assert all(block.section_type == "body" for block in blocks)


def test_chunk_to_blocks_trusts_stored_appendix_label():
    chunk = _make_chunk(
        COVER_PAGE,
        {
            "section_type": "appendix_list",
            "is_list_zone": True,
            "heading_path": "附件内容（自动转换）",
        },
    )

    blocks = _chunk_to_blocks([chunk])

    assert blocks
    assert all(block.section_type == "appendix_list" for block in blocks)


def test_chunk_to_blocks_reclassifies_unlabeled_payload():
    chunk = _make_chunk("立讯精密、仕佳光子、天孚通信", {})

    blocks = _chunk_to_blocks([chunk])

    assert blocks
    assert blocks[0].section_type == "appendix_list"


def test_chunk_to_blocks_uses_stored_heading_path_for_headingless_chunks():
    chunk = _make_chunk("- 立讯精密\n- 仕佳光子", {"heading_path": "相关标的"})

    blocks = _chunk_to_blocks([chunk])

    assert blocks
    assert blocks[0].section_type == "appendix_list"


@pytest.mark.asyncio
async def test_title_block_survives_merge_into_chunk_metadata():
    with patch(
        "app.ingest.analyze_document",
        new=AsyncMock(
            return_value=LLMAnalysis(
                summary="国新文化披露回购报告。",
                table_narrative="",
                keywords=["国新文化"],
            )
        ),
    ), patch("app.ingest.acount_embedding_input_tokens", new=AsyncMock(return_value=None)):
        nodes = await process_file(
            "issuer.md",
            "# 国新文化回购报告\n\n国新文化发布回购股份报告书。",
            ingest_date="2026-05-06",
            doc_hash="issuer-hash",
        )

    title_nodes = [node for node in nodes if node.metadata["section_type"] == "title"]
    body_nodes = [node for node in nodes if node.metadata["section_type"] == "body"]

    assert title_nodes
    assert "国新文化回购报告" in title_nodes[0].metadata["original_text"]
    assert body_nodes

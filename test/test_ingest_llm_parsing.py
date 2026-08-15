from types import SimpleNamespace

import pytest

import app.ingest as ingest
from app.ingest import (
    _build_analysis_context,
    _extract_llm_analysis_payload,
    _validate_analysis_payload,
)
from app.models import LLMAnalysis
from app.openai_utils import EmptyLLMResponseError


def test_extract_llm_analysis_payload_prefers_response_text_json():
    response = SimpleNamespace(
        text='{"summary":"ok","table_narrative":"","keywords":["a"]}',
        raw=None,
    )

    payload, source = _extract_llm_analysis_payload(response)

    assert payload["summary"] == "ok"
    assert payload["keywords"] == ["a"]
    assert source == "response.text"


def test_extract_llm_analysis_payload_recovers_json_substring():
    response = SimpleNamespace(
        text='下面是结果：\n```json\n{"summary":"ok","table_narrative":"","keywords":[]}\n```\n请查收',
        raw=None,
    )

    payload, source = _extract_llm_analysis_payload(response)

    assert payload["summary"] == "ok"
    assert payload["keywords"] == []
    assert source == "response.text:substring"


def test_extract_llm_analysis_payload_falls_back_to_raw_message_content():
    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"summary":"raw","table_narrative":"","keywords":["x"]}',
                    reasoning_content="ignored",
                    reasoning="ignored",
                ),
                text=None,
            )
        ]
    )
    response = SimpleNamespace(text="", raw=raw)

    payload, source = _extract_llm_analysis_payload(response)

    assert payload["summary"] == "raw"
    assert payload["keywords"] == ["x"]
    assert source == "raw.message.content"


def test_extract_llm_analysis_payload_falls_back_to_reasoning_json():
    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    reasoning_content='推理如下：{"summary":"reasoned","table_narrative":"","keywords":["r"]}',
                    reasoning=None,
                ),
                text=None,
            )
        ]
    )
    response = SimpleNamespace(text="", raw=raw)

    payload, source = _extract_llm_analysis_payload(response)

    assert payload["summary"] == "reasoned"
    assert payload["keywords"] == ["r"]
    assert source == "raw.message.reasoning_content:substring"


def test_validate_analysis_payload_empty():
    with pytest.raises(EmptyLLMResponseError):
        _validate_analysis_payload(SimpleNamespace(text=""))


def test_validate_analysis_payload_valid():
    analysis = _validate_analysis_payload(
        SimpleNamespace(text='{"summary":"ok","table_narrative":"","keywords":["a"]}')
    )

    assert isinstance(analysis, LLMAnalysis)
    assert analysis.summary == "ok"
    assert analysis.keywords == ["a"]


def test_analysis_context_short_text_unchanged():
    assert _build_analysis_context("short doc") == "short doc"


def test_analysis_context_includes_head_and_tail(monkeypatch):
    monkeypatch.setattr(ingest, "INGEST_ANALYSIS_CHAR_LIMIT", 1000)
    text = "头" * 400 + "中" * 1000 + "尾" * 400
    assert len(text) > ingest.INGEST_ANALYSIS_CHAR_LIMIT

    context = _build_analysis_context(text)

    assert context.startswith("头" * 100)
    assert "尾" * 200 in context
    assert "...[中段内容省略]..." in context


def test_analysis_context_tail_captures_appendix_keywords(monkeypatch):
    monkeypatch.setattr(ingest, "INGEST_ANALYSIS_CHAR_LIMIT", 3000)
    marker = "受益标的：600519 贵州茅台"
    text = "x" * 2900 + "。" * 240 + marker
    assert len(text) > ingest.INGEST_ANALYSIS_CHAR_LIMIT

    context = _build_analysis_context(text)

    assert marker in context

import datetime
from types import SimpleNamespace

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from qdrant_client.http.exceptions import UnexpectedResponse

from app import core
from app.core import (
    KeywordFilterPostprocessor,
    LODSearchResult,
    _ensure_hybrid_collection,
    perform_hierarchical_search,
)
from app.ingest import DocumentAnalysisError, compute_doc_hash, process_file
from app.main import IngestOutcome, _parse_epoch_date
from app.models import LLMAnalysis

@pytest.fixture
def mock_deps():
    # Mock ingest analysis
    with patch("app.ingest.analyze_document", new_callable=AsyncMock) as mock_analyze:
        mock_analyze.return_value = LLMAnalysis(
            summary="Summary", table_narrative="", keywords=["k1"]
        )
        # Mock Qdrant checks
        with patch("app.main.adoc_exists", new_callable=AsyncMock) as mock_exists:
            mock_exists.return_value = False
            # Mock DB insert
            with patch("app.main.insert_nodes", new_callable=AsyncMock) as mock_insert:
                mock_insert.return_value = None
                # Mock Query Engine
                with patch("app.main.get_query_engine") as mock_engine_builder:
                    mock_engine = MagicMock()
                    mock_engine.aquery = AsyncMock(return_value=MagicMock(
                        source_nodes=[], __str__=lambda x: "Answer"
                    ))
                    mock_engine_builder.return_value = mock_engine
                    yield {
                        "analyze": mock_analyze,
                        "insert": mock_insert,
                        "engine_builder": mock_engine_builder
                    }

def test_ingest_with_scope(mock_deps, client):
    response = client.post(
        "/ingest/text",
        json={
            "content": "Test content",
            "filename": "test.md",
            "scope": "myscope"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["scope"] == "myscope"
    assert data["filename"] == "test.md"

def test_chat_with_scope(mock_deps, client):
    response = client.post(
        "/chat",
        json={
            "query": "Test",
            "scope": "myscope"
        }
    )
    assert response.status_code == 200
    # Verify get_query_engine was called with scope
    mock_deps["engine_builder"].assert_called()
    call_kwargs = mock_deps["engine_builder"].call_args.kwargs
    assert call_kwargs.get("scope") == "myscope"

def test_chat_lod_endpoint(client):
    # Mock specifically for LOD endpoint which uses perform_hierarchical_search
    with patch("app.main.perform_hierarchical_search", new_callable=AsyncMock) as mock_hier:
        mock_hier.return_value = LODSearchResult(
            response=MagicMock(source_nodes=[], __str__=lambda x: "LOD Answer")
        )
        response = client.post(
            "/chat/lod",
            json={
                "query": "Test",
                "scope": "myscope",
                "filename": "target.md",
                "filename_contains": "target",
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "LOD Answer"
        mock_hier.assert_called_once()
        kwargs = mock_hier.call_args.kwargs
        assert kwargs["scope"] == "myscope"
        assert kwargs["filename"] == "target.md"
        assert kwargs["filename_contains"] == "target"


def test_parse_epoch_date_supports_milliseconds():
    sec = _parse_epoch_date("1700000000")
    ms = _parse_epoch_date("1700000000000")
    assert sec is not None
    assert sec == ms


def test_ingest_text_default_date_uses_app_timezone(client):
    fixed_now = datetime.datetime(
        2026, 2, 1, 0, 30, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=8))
    )
    captured = {}

    async def _fake_process(
        filename: str,
        content: str,
        ingest_date: str | None,
        force_update: bool = False,
        scope: str | None = None,
        doc_hash: str | None = None,
    ):
        captured["ingest_date"] = ingest_date
        return IngestOutcome([], False, "fake_hash")

    with patch("app.main.now_in_app_tz", return_value=fixed_now), patch(
        "app.main._process_and_insert_content", new=AsyncMock(side_effect=_fake_process)
    ):
        response = client.post("/ingest/text", json={"content": "Test content"})

    assert response.status_code == 200
    assert captured.get("ingest_date") == "2026-02-01"


def test_chat_source_includes_scope(client):
    class FakeResponse:
        def __init__(self):
            self.source_nodes = [
                NodeWithScore(
                    node=TextNode(
                        text="example text",
                        metadata={
                            "filename": "scope_test.md",
                            "date": "2026-01-01",
                            "keywords": "k1",
                            "original_text": "example text",
                            "scope": "reports/2026",
                        },
                    ),
                    score=0.88,
                )
            ]

        def __str__(self):
            return "answer"

    class FakeEngine:
        async def aquery(self, query):
            return FakeResponse()

    with patch("app.main.get_query_engine", return_value=FakeEngine()):
        response = client.post("/chat", json={"query": "scope?"})
    assert response.status_code == 200
    source = response.json()["sources"][0]
    assert source["scope"] == "reports/2026"


def test_chat_lod_source_includes_scope(client):
    class FakeResponse:
        def __init__(self):
            self.source_nodes = [
                NodeWithScore(
                    node=TextNode(
                        text="lod example text",
                        metadata={
                            "filename": "lod_scope_test.md",
                            "date": "2026-01-02",
                            "keywords": "k2",
                            "original_text": "lod example text",
                            "scope": "reports/lod/2026",
                        },
                    ),
                    score=0.77,
                )
            ]

        def __str__(self):
            return "lod answer"

    with patch(
        "app.main.perform_hierarchical_search",
        new=AsyncMock(return_value=LODSearchResult(response=FakeResponse())),
    ):
        response = client.post("/chat/lod", json={"query": "lod scope?"})
    assert response.status_code == 200
    source = response.json()["sources"][0]
    assert source["scope"] == "reports/lod/2026"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_keyword_filter_matches_scope_tokens_and_strength_aliases():
    medium_node = NodeWithScore(
        node=TextNode(
            text="agent report chunk",
            metadata={
                "filename": "agent_analysis_300037_SZ_20260329_WATCH.md",
                "keywords": "300037.SZ,新宙邦,电解液",
                "scope": "agent_report|stock=300037.SZ|signal=WATCH|confidence=2|keywords=WATCH-MEDIUM-300037.SZ-300037",
            },
        ),
        score=0.9,
    )
    high_node = NodeWithScore(
        node=TextNode(
            text="high conviction agent report chunk",
            metadata={
                "filename": "agent_analysis_000000_GROUP_20260401_LONG.md",
                "scope": "agent_report|stock=000000.GROUP|signal=LONG|confidence=3|keywords=LONG-HIGH-000000.GROUP",
            },
        ),
        score=0.9,
    )

    assert KeywordFilterPostprocessor({"moderate"}, set())._postprocess_nodes([medium_node])
    assert KeywordFilterPostprocessor({"strong"}, set())._postprocess_nodes([high_node])
    assert KeywordFilterPostprocessor({"long"}, set())._postprocess_nodes([high_node])
    assert KeywordFilterPostprocessor({"weak"}, set())._postprocess_nodes([]) == []
    assert not KeywordFilterPostprocessor({"weak"}, set())._postprocess_nodes([medium_node])


def _build_keyword_filters(**kwargs):
    class FakeIndex:
        def __init__(self):
            self.kwargs = None

        def as_query_engine(self, **outer_kwargs):
            self.kwargs = outer_kwargs
            return MagicMock()

    fake_index = FakeIndex()
    with patch("app.core._get_index", return_value=fake_index):
        core.get_query_engine(**kwargs)
    return fake_index.kwargs


def _collect_keyword_values(items, operator):
    values = set()
    for item in items:
        if isinstance(item, MetadataFilters):
            values |= _collect_keyword_values(item.filters, operator)
        elif item.key == "keyword_list" and item.operator == operator:
            if isinstance(item.value, list):
                values |= set(item.value)
            else:
                values.add(item.value)
    return values


def _keyword_prefilter_matches(items, stored_keyword_list):
    """Evaluate the keyword_list conditions the way Qdrant does: MatchAny and
    MatchValue match array elements, top-level clauses are ANDed, a Filter in
    `must` matches when its `should` list has at least one hit."""
    for item in items:
        if isinstance(item, MetadataFilters):
            if item.condition == FilterCondition.OR:
                if not any(
                    _keyword_prefilter_matches([sub], stored_keyword_list)
                    for sub in item.filters
                ):
                    return False
            elif not _keyword_prefilter_matches(item.filters, stored_keyword_list):
                return False
        elif item.key != "keyword_list":
            continue
        elif item.operator == FilterOperator.IN:
            if not any(stored in item.value for stored in stored_keyword_list):
                return False
        elif item.operator == FilterOperator.EQ:
            if item.value not in stored_keyword_list:
                return False
    return True


def test_get_query_engine_builds_case_variant_keyword_prefilters():
    """AR-02: keywords_any/keywords_all must become Qdrant pre-filters on
    keyword_list so matching chunks are not dropped by top-k truncation.
    keyword_list is stored verbatim (PPI/CPI/Codex) while the prefilter is an
    exact match, so each query keyword carries every casing it can be stored in.
    """

    engine_kwargs = _build_keyword_filters(
        keywords_any=["NVDA", " GPU "],
        keywords_all=["财报", "PPI"],
    )

    filters = engine_kwargs["filters"]
    assert filters is not None
    items = filters.filters
    any_items = [
        f
        for f in items
        if isinstance(f, MetadataFilter)
        and f.key == "keyword_list"
        and f.operator == FilterOperator.IN
    ]
    assert len(any_items) == 1
    assert set(any_items[0].value) == {
        "NVDA",
        "nvda",
        "Nvda",
        "GPU",
        "gpu",
        "Gpu",
    }

    assert _collect_keyword_values(items, FilterOperator.EQ) == {
        "财报",
        "PPI",
        "ppi",
        "Ppi",
    }
    variant_groups = [item for item in items if isinstance(item, MetadataFilters)]
    assert len(variant_groups) == 1
    assert variant_groups[0].condition == FilterCondition.OR
    assert {f.value for f in variant_groups[0].filters} == {"PPI", "ppi", "Ppi"}

    # The post-filter keeps its lowercased contract.
    keyword_postprocessor = next(
        p for p in engine_kwargs["node_postprocessors"] if isinstance(p, KeywordFilterPostprocessor)
    )
    assert keyword_postprocessor._any_set == {"nvda", "gpu"}
    assert keyword_postprocessor._all_set == {"财报", "ppi"}


def test_get_query_engine_keyword_prefilter_matches_stored_original_casing():
    """Production case: keyword_list stores "PPI" but queries arrive lowercase.
    The prefilter must match the stored original casing."""

    engine_kwargs = _build_keyword_filters(keywords_any=["ppi"])
    items = engine_kwargs["filters"].filters
    any_item = next(f for f in items if f.operator == FilterOperator.IN)
    assert "PPI" in any_item.value
    assert "ppi" in any_item.value
    assert _keyword_prefilter_matches(items, ["PPI", "CPI", "社融"])
    codex_items = _build_keyword_filters(keywords_any=["codex"])["filters"].filters
    assert _keyword_prefilter_matches(codex_items, ["Codex"])

    # keywords_all keeps AND semantics per keyword while allowing any casing.
    items = _build_keyword_filters(keywords_all=["ppi", "cpi"])["filters"].filters
    assert _keyword_prefilter_matches(items, ["PPI", "CPI"])
    assert _keyword_prefilter_matches(items, ["PPI", "cpi"])
    assert not _keyword_prefilter_matches(items, ["PPI"])

    # Keywords without case-sensitive characters dedupe to a single clause.
    items = _build_keyword_filters(keywords_all=["财报"])["filters"].filters
    assert len(items) == 1
    assert items[0].operator == FilterOperator.EQ
    assert items[0].value == "财报"

    # An unrelated keyword still does not match.
    items = _build_keyword_filters(keywords_any=["gpu"])["filters"].filters
    assert not _keyword_prefilter_matches(items, ["收益率曲线", "PPI"])


def test_get_query_engine_omits_keyword_prefilter_when_empty():
    class FakeIndex:
        def __init__(self):
            self.kwargs = None

        def as_query_engine(self, **kwargs):
            self.kwargs = kwargs
            return MagicMock()

    fake_index = FakeIndex()
    with patch("app.core._get_index", return_value=fake_index):
        core.get_query_engine()

    filters = fake_index.kwargs["filters"]
    assert filters is None or not any(
        f.key == "keyword_list" for f in filters.filters
    )


def test_ensure_hybrid_collection_tolerates_concurrent_create_conflict():
    class RaceClient:
        def __init__(self):
            self.exists_calls = 0
            self.indexes = []

        def collection_exists(self, _collection_name):
            self.exists_calls += 1
            return self.exists_calls > 1

        def create_collection(self, **_kwargs):
            raise UnexpectedResponse(409, "Conflict", b"already exists", {})

        def create_payload_index(self, **kwargs):
            self.indexes.append(kwargs["field_name"])

        def get_collection(self, _collection_name):
            return SimpleNamespace(payload_schema={})

    client = RaceClient()

    _ensure_hybrid_collection(client, "race", 1536)

    assert client.indexes == [
        "date_numeric",
        "doc_hash",
        "scope",
        "filename",
        "keyword_list",
    ]


@pytest.mark.asyncio
async def test_lod_l2_keeps_original_filters():
    l1_nodes = [
        NodeWithScore(
            node=TextNode(
                text="l1",
                metadata={
                    "filename": "same.md",
                    "scope": "scope-a",
                    "keywords": "k1",
                },
            ),
            score=0.8,
        )
    ]

    class FakeL1Engine:
        async def aretrieve(self, _query_bundle):
            return l1_nodes

    class FakeL2Engine:
        async def aquery(self, _query):
            return MagicMock(source_nodes=[], __str__=lambda _self: "answer")

    with patch("app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]) as mock_get:
        await perform_hierarchical_search(
            query="test",
            scope="scope-a",
            start_date="2026-01-01",
            end_date="2026-12-31",
            filename_contains="same",
            keywords_any=["moderate"],
            keywords_all=["k1"],
        )

    l2_kwargs = mock_get.call_args_list[1].kwargs
    assert l2_kwargs["start_date"] == "2026-01-01"
    assert l2_kwargs["end_date"] == "2026-12-31"
    assert l2_kwargs["filename_contains"] == "same"
    assert l2_kwargs["doc_identities"] == [("same.md", "scope-a")]
    assert l2_kwargs["scope"] == "scope-a"
    assert l2_kwargs["keywords_any"] == ["moderate"]
    assert l2_kwargs["keywords_all"] == ["k1"]


@pytest.mark.asyncio
async def test_lod_l2_uses_scoped_doc_identity_without_scope_filter():
    l1_nodes = [
        NodeWithScore(
            node=TextNode(text="a", metadata={"filename": "same.md", "scope": "scope-a"}),
            score=0.9,
        ),
        NodeWithScore(
            node=TextNode(text="b", metadata={"filename": "same.md", "scope": "scope-b"}),
            score=0.8,
        ),
    ]

    class FakeL1Engine:
        async def aretrieve(self, _query_bundle):
            return l1_nodes

    class FakeL2Engine:
        async def aquery(self, _query):
            return MagicMock(source_nodes=[], __str__=lambda _self: "answer")

    with patch("app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]) as mock_get:
        await perform_hierarchical_search(query="test", top_docs=1)

    l2_kwargs = mock_get.call_args_list[1].kwargs
    assert l2_kwargs["doc_identities"] == [("same.md", "scope-a")]


def test_ingest_scope_dedup_is_scoped(client):
    content = "Scoped content"
    expected_hash = compute_doc_hash(content)

    with patch("app.main.adoc_exists", new=AsyncMock(return_value=True)) as mock_exists:
        response = client.post(
            "/ingest/text",
            json={"content": content, "filename": "scoped.md", "scope": "reports/2026"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "skipped"
    mock_exists.assert_awaited_once_with(expected_hash, scope="reports/2026")


def test_documents_api_includes_scope(client):
    docs = [
        {
            "filename": "scoped.md",
            "date": "2026-01-01",
            "chunks": 3,
            "scope": "reports/2026",
        }
    ]
    with patch("app.main.list_all_documents", new=AsyncMock(return_value=docs)):
        response = client.get("/documents")

    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["scope"] == "reports/2026"


def test_documents_api_passes_limit_and_search(client):
    with patch("app.main.list_all_documents", new=AsyncMock(return_value=[])) as mock_list:
        response = client.get("/documents", params={"limit": 25, "search": "alpha"})

    assert response.status_code == 200
    mock_list.assert_awaited_once_with(limit=25, search="alpha")


@pytest.mark.asyncio
async def test_list_all_documents_stops_after_limit_and_counts_selected_docs(monkeypatch):
    class FakePoint:
        def __init__(self, payload):
            self.payload = payload

    class FakeCount:
        def __init__(self, count):
            self.count = count

    class FakeClient:
        def __init__(self):
            self.scroll_calls = 0
            self.count_calls = []

        async def scroll(self, **kwargs):
            self.scroll_calls += 1
            assert kwargs["limit"] == 1000
            return (
                [
                    FakePoint({"filename": "b.md", "date": "2026-01-02", "scope": "beta"}),
                    FakePoint({"filename": "a.md", "date": "2026-01-01"}),
                    FakePoint({"filename": "c.md", "date": "2026-01-03"}),
                ],
                "next-page",
            )

        async def count(self, **kwargs):
            self.count_calls.append(kwargs)
            return FakeCount(7)

    fake_client = FakeClient()
    monkeypatch.setenv("DOCUMENT_LIST_COUNT_CONCURRENCY", "2")
    monkeypatch.setattr(core, "_get_async_client", lambda: fake_client)
    monkeypatch.setattr(core, "_get_collection_name", lambda: "docs")

    docs = await core.list_all_documents(limit=2)

    assert fake_client.scroll_calls == 1
    assert len(fake_client.count_calls) == 2
    assert docs == [
        {"filename": "a.md", "date": "2026-01-01", "chunks": 7, "scope": None},
        {"filename": "b.md", "date": "2026-01-02", "chunks": 7, "scope": "beta"},
    ]


def test_force_update_analysis_failure_does_not_delete_existing_doc(client):
    with patch(
        "app.main.process_file",
        new=AsyncMock(side_effect=DocumentAnalysisError("analyzer down")),
    ), patch(
        "app.main.insert_nodes",
        new=AsyncMock(return_value=None),
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes",
        new=AsyncMock(return_value=True),
    ) as mock_delete, patch(
        "app.main.delete_nodes_from_chunk_index",
        new=AsyncMock(return_value=True),
    ) as mock_tail_prune:
        response = client.post(
            "/ingest/text",
            json={
                "content": "replacement content",
                "filename": "same.md",
                "force_update": True,
            },
        )

    assert response.status_code == 503
    mock_insert.assert_not_awaited()
    mock_delete.assert_not_awaited()
    mock_tail_prune.assert_not_awaited()


def test_force_update_prunes_old_doc_after_successful_insert(client):
    content = "replacement content"
    expected_hash = compute_doc_hash(content)
    nodes = [
        TextNode(
            text=content,
            metadata={
                "filename": "same.md",
                "doc_hash": expected_hash,
                "date": "2026-01-01",
            },
        )
    ]
    state = core.DocPipelineState(
        doc_hashes={"older-doc-hash"},
        chunk_indices={0, 1, 2},
        pipeline_versions={1},
        chunks_by_hash={"older-doc-hash": {0, 1, 2}},
    )

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ), patch("app.main.process_file", new=AsyncMock(return_value=nodes)), patch(
        "app.main.insert_nodes",
        new=AsyncMock(return_value=None),
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes",
        new=AsyncMock(return_value=True),
    ) as mock_delete:
        response = client.post(
            "/ingest/text",
            json={
                "content": content,
                "filename": "same.md",
                "force_update": True,
            },
        )

    assert response.status_code == 200
    mock_insert.assert_awaited_once_with(nodes)
    mock_delete.assert_awaited_once_with(
        "same.md", ["older-doc-hash"], scope=None
    )


def test_delete_document_passes_scope(client):
    with patch(
        "app.main.delete_nodes_by_filename",
        new=AsyncMock(return_value=True),
    ) as mock_delete:
        response = client.delete("/documents/demo.md", params={"scope": "reports/2026"})

    assert response.status_code == 200
    mock_delete.assert_awaited_once_with("demo.md", scope="reports/2026")


def test_documents_ui_delete_uses_scoped_query(client):
    docs = [
        {
            "filename": "scoped.md",
            "date": "2026-01-01",
            "chunks": 1,
            "scope": "reports/2026",
        }
    ]
    with patch("app.main.list_all_documents", new=AsyncMock(return_value=docs)):
        response = client.get("/ui/documents")

    assert response.status_code == 200
    assert "scope=reports/2026" in response.text


@pytest.mark.asyncio
async def test_process_file_node_ids_include_scope():
    with patch("app.ingest.analyze_document", new=AsyncMock(return_value=LLMAnalysis())):
        nodes_a = await process_file(
            "same.md",
            "same content",
            ingest_date="2026-01-01",
            doc_hash="same-hash",
            scope="a",
        )
        nodes_b = await process_file(
            "same.md",
            "same content",
            ingest_date="2026-01-01",
            doc_hash="same-hash",
            scope="b",
        )

    assert nodes_a
    assert nodes_b
    assert nodes_a[0].id_ != nodes_b[0].id_


def test_chat_cache_cleared_after_successful_ingest(client):
    call_count = {"n": 0}

    class FakeResponse:
        def __init__(self, idx: int):
            self.source_nodes = [
                NodeWithScore(
                    node=TextNode(
                        text=f"text-{idx}",
                        metadata={
                            "filename": f"file-{idx}.md",
                            "date": "2026-01-01",
                            "original_text": f"text-{idx}",
                        },
                    ),
                    score=0.9,
                )
            ]
            self._answer = f"answer-{idx}"

        def __str__(self):
            return self._answer

    class FakeEngine:
        async def aquery(self, query):
            call_count["n"] += 1
            return FakeResponse(call_count["n"])

    async def fake_process_file(
        filename: str,
        content: str,
        ingest_date: str | None = None,
        doc_hash: str | None = None,
        scope: str | None = None,
    ):
        return [
            TextNode(
                text=content,
                metadata={
                    "filename": filename,
                    "date": ingest_date or "2026-01-01",
                    "date_numeric": 20260101,
                    "doc_hash": doc_hash,
                    "keywords": "",
                    "keyword_list": [],
                    "original_text": content,
                },
            )
        ]

    with patch("app.main.get_query_engine", return_value=FakeEngine()), patch(
        "app.main.adoc_exists", new=AsyncMock(return_value=False)
    ), patch("app.main.process_file", new=AsyncMock(side_effect=fake_process_file)), patch(
        "app.main.insert_nodes", new=AsyncMock(return_value=None)
    ):
        from app.main import CACHE

        CACHE.clear()
        first = client.post("/chat", json={"query": "same question"})
        ingest = client.post(
            "/ingest/text", json={"content": "new content", "filename": "new.md"}
        )
        second = client.post("/chat", json={"query": "same question"})

    assert first.status_code == 200
    assert ingest.status_code == 200
    assert second.status_code == 200
    assert first.json()["answer"] == "answer-1"
    assert second.json()["answer"] == "answer-2"
    assert call_count["n"] == 2

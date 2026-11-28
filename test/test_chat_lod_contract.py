"""Contract tests for /chat & LOD fixes (plan todo 22: D20-D23).

D20: a rerank-degraded /chat result must not be written to the query cache.
D21: /chat/lod must pass through skip_rerank/skip_generation and report the
     real rerank_degraded value of the L2 rerank attempt.
D22: the LOD L2 stage must filter to the exact (filename, scope) identities L1
     selected, not a filenames x scopes cross product.
D23: the /chat skip_generation branch must map upstream errors like the
     generation branch (503 transient + Retry-After / 502 permanent).
"""

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from cachetools import TTLCache
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilters,
)
from llama_index.vector_stores.qdrant.base import QdrantVectorStore
from qdrant_client.http import models as qdrant_models

from app import core
from app import main as main_module
from app.core import perform_hierarchical_search


def _rate_limit_error():
    from openai import RateLimitError

    request = httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return RateLimitError(
        message="rps exhausted",
        response=httpx.Response(429, request=request, headers={"retry-after": "12"}),
        body=None,
    )


def _forbidden_error():
    from openai import APIStatusError

    request = httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return APIStatusError(
        message="Authorization failed",
        response=httpx.Response(403, request=request),
        body=None,
    )


# ---------------------------------------------------------------------------
# D20: degraded results must not be cached
# ---------------------------------------------------------------------------


def test_chat_degraded_generation_not_cached(client, monkeypatch):
    """A rerank-degraded response must not poison the query cache."""

    class DegradedEngine:
        _node_postprocessors = [SimpleNamespace(degraded=True)]

        async def aquery(self, query):
            return SimpleNamespace(source_nodes=[])

    monkeypatch.setattr(main_module, "CACHE", TTLCache(maxsize=10, ttl=3600))
    with patch("app.main.get_query_engine", return_value=DegradedEngine()):
        response = client.post("/chat", json={"query": "degraded-no-cache-q"})

    assert response.status_code == 200
    body = response.json()
    assert body["rerank_degraded"] is True
    assert len(main_module.CACHE) == 0


def test_chat_healthy_generation_is_cached(client, monkeypatch):
    """Control case: a healthy generation result still populates the cache."""

    class HealthyEngine:
        _node_postprocessors = [SimpleNamespace(degraded=False)]

        async def aquery(self, query):
            return SimpleNamespace(source_nodes=[])

    monkeypatch.setattr(main_module, "CACHE", TTLCache(maxsize=10, ttl=3600))
    with patch("app.main.get_query_engine", return_value=HealthyEngine()):
        response = client.post("/chat", json={"query": "healthy-cache-q"})

    assert response.status_code == 200
    body = response.json()
    assert body["rerank_degraded"] is False
    assert len(main_module.CACHE) == 1


# ---------------------------------------------------------------------------
# D21: LOD passthrough of skip flags + real rerank_degraded
# ---------------------------------------------------------------------------


def _l1_nodes():
    return [
        NodeWithScore(
            node=TextNode(
                text="l1 a", metadata={"filename": "alpha.md", "scope": "A"}
            ),
            score=0.9,
        ),
        NodeWithScore(
            node=TextNode(
                text="l1 b", metadata={"filename": "beta.md", "scope": "B"}
            ),
            score=0.8,
        ),
    ]


def _l2_nodes():
    return [
        NodeWithScore(
            node=TextNode(
                text="l2 text",
                metadata={
                    "filename": "alpha.md",
                    "scope": "A",
                    "original_text": "alpha snippet",
                },
            ),
            score=0.8,
        )
    ]


def test_chat_lod_skips_rerank_and_generation(client):
    """skip_rerank/skip_generation must reach both LOD stages; the
    retrieval-only path must answer from stitched snippets."""

    class FakeL1Engine:
        async def aretrieve(self, _query_bundle):
            return _l1_nodes()

        async def aquery(self, _query):
            raise AssertionError("L1 must not generate")

    class FakeL2Engine:
        _node_postprocessors = [SimpleNamespace(degraded=False)]

        async def aretrieve(self, _query_bundle):
            return _l2_nodes()

        async def aquery(self, _query):
            raise AssertionError("skip_generation must not call L2 generation")

    with patch(
        "app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]
    ) as mock_get:
        response = client.post(
            "/chat/lod",
            json={"query": "lod skip q", "skip_rerank": True, "skip_generation": True},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "alpha snippet"
    assert body["rerank_degraded"] is False
    assert body["sources"][0]["filename"] == "alpha.md"
    l1_kwargs = mock_get.call_args_list[0].kwargs
    l2_kwargs = mock_get.call_args_list[1].kwargs
    assert l1_kwargs["skip_rerank"] is True
    assert l2_kwargs["skip_rerank"] is True


def test_chat_lod_default_reranks_once(client):
    """With defaults LOD must spend exactly one rerank call (L2 only)."""

    class FakeL1Engine:
        _node_postprocessors = [SimpleNamespace(degraded=False)]

        async def aretrieve(self, _query_bundle):
            return _l1_nodes()

    class FakeL2Engine:
        _node_postprocessors = [SimpleNamespace(degraded=False)]

        async def aquery(self, _query):
            return MagicMock(
                source_nodes=_l2_nodes(), __str__=lambda _self: "lod answer"
            )

    with patch(
        "app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]
    ) as mock_get:
        response = client.post("/chat/lod", json={"query": "lod default q"})

    assert response.status_code == 200
    l1_kwargs = mock_get.call_args_list[0].kwargs
    l2_kwargs = mock_get.call_args_list[1].kwargs
    # L1 is document selection only (no rerank); the single rerank lives in L2.
    assert l1_kwargs["skip_rerank"] is True
    assert l2_kwargs["skip_rerank"] is False


def test_chat_lod_reports_real_rerank_degraded(client):
    """rerank_degraded must report the L2 reranker's real state, not a
    hardcoded default."""

    class FakeL1Engine:
        async def aretrieve(self, _query_bundle):
            return _l1_nodes()

    class FakeL2Engine:
        _node_postprocessors = [SimpleNamespace(degraded=True)]

        async def aquery(self, _query):
            return MagicMock(source_nodes=[], __str__=lambda _self: "lod answer")

    with patch(
        "app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]
    ):
        response = client.post("/chat/lod", json={"query": "lod degraded q"})

    assert response.status_code == 200
    assert response.json()["rerank_degraded"] is True


# ---------------------------------------------------------------------------
# D22: L2 must filter to the exact selected doc identities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lod_l2_filters_to_selected_doc_identities():
    """L1 selects (alpha.md, A) and (beta.md, B); the collection also holds
    (alpha.md, B) which L1 did NOT select. The old filenames_in x scopes_in
    cross product let that unselected doc leak into the focused stage."""

    l1_nodes = [
        NodeWithScore(
            node=TextNode(
                text="a", metadata={"filename": "alpha.md", "scope": "A"}
            ),
            score=0.9,
        ),
        NodeWithScore(
            node=TextNode(
                text="b", metadata={"filename": "beta.md", "scope": "B"}
            ),
            score=0.8,
        ),
    ]

    class FakeL1Engine:
        async def aretrieve(self, _query_bundle):
            return l1_nodes

    class FakeL2Engine:
        async def aquery(self, _query):
            return MagicMock(source_nodes=[], __str__=lambda _self: "answer")

    with patch(
        "app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]
    ) as mock_get:
        await perform_hierarchical_search(query="test", top_docs=2)

    l2_kwargs = mock_get.call_args_list[1].kwargs
    assert l2_kwargs["doc_identities"] == [("alpha.md", "A"), ("beta.md", "B")]
    assert "filenames_in" not in l2_kwargs
    assert "scopes_in" not in l2_kwargs


@pytest.mark.asyncio
async def test_lod_l2_keeps_unscoped_selected_doc():
    """A selected doc without scope must survive the identity filter: None
    scope must round-trip instead of disabling the scope restriction."""

    l1_nodes = [
        NodeWithScore(
            node=TextNode(text="a", metadata={"filename": "alpha.md"}),
            score=0.9,
        ),
        NodeWithScore(
            node=TextNode(
                text="b", metadata={"filename": "beta.md", "scope": "B"}
            ),
            score=0.8,
        ),
    ]

    class FakeL1Engine:
        async def aretrieve(self, _query_bundle):
            return l1_nodes

    class FakeL2Engine:
        async def aquery(self, _query):
            return MagicMock(source_nodes=[], __str__=lambda _self: "answer")

    with patch(
        "app.core.get_query_engine", side_effect=[FakeL1Engine(), FakeL2Engine()]
    ) as mock_get:
        await perform_hierarchical_search(query="test", top_docs=2)

    l2_kwargs = mock_get.call_args_list[1].kwargs
    assert l2_kwargs["doc_identities"] == [("alpha.md", None), ("beta.md", "B")]


def test_get_query_engine_builds_doc_identity_filter():
    class FakeIndex:
        def __init__(self):
            self.kwargs = None

        def as_query_engine(self, **kwargs):
            self.kwargs = kwargs
            return MagicMock()

    fake_index = FakeIndex()
    with patch("app.core._get_index", return_value=fake_index):
        core.get_query_engine(
            doc_identities=[
                ("alpha.md", "A"),
                ("beta.md", "B"),
                ("gamma.md", None),
            ]
        )

    filters = fake_index.kwargs["filters"]
    assert filters is not None
    assert filters.condition == FilterCondition.AND
    identity_blocks = [f for f in filters.filters if isinstance(f, MetadataFilters)]
    assert len(identity_blocks) == 1
    block = identity_blocks[0]
    assert block.condition == FilterCondition.OR
    assert len(block.filters) == 3

    def as_pairs(group):
        return {(f.key, f.value) for f in group.filters}

    assert as_pairs(block.filters[0]) == {("filename", "alpha.md"), ("scope", "A")}
    assert as_pairs(block.filters[1]) == {("filename", "beta.md"), ("scope", "B")}
    gamma_items = {
        (f.key, f.value, f.operator) for f in block.filters[2].filters
    }
    assert gamma_items == {
        ("filename", "gamma.md", FilterOperator.EQ),
        ("scope", None, FilterOperator.IS_EMPTY),
    }


def test_doc_identity_filter_translates_to_qdrant():
    """The OR-of-AND identity filter must survive the qdrant adapter
    translation (nested filters + IS_EMPTY are both supported there)."""

    class FakeIndex:
        def __init__(self):
            self.kwargs = None

        def as_query_engine(self, **kwargs):
            self.kwargs = kwargs
            return MagicMock()

    fake_index = FakeIndex()
    with patch("app.core._get_index", return_value=fake_index):
        core.get_query_engine(
            doc_identities=[("alpha.md", "A"), ("gamma.md", None)]
        )

    identity = [
        f
        for f in fake_index.kwargs["filters"].filters
        if isinstance(f, MetadataFilters)
    ][0]
    # _build_subfilter is an instance method that recurses through self, so
    # bind it to a minimal shim instead of constructing a full store/client.
    shim = SimpleNamespace()
    shim._build_subfilter = QdrantVectorStore._build_subfilter.__get__(shim)
    qdrant_filter = shim._build_subfilter(identity)

    assert len(qdrant_filter.should) == 2
    alpha_branch = qdrant_filter.should[0]
    assert len(alpha_branch.must) == 2
    gamma_branch = qdrant_filter.should[1]
    assert any(
        isinstance(c, qdrant_models.IsEmptyCondition) for c in gamma_branch.must
    )


# ---------------------------------------------------------------------------
# D23: skip_generation error mapping aligns with the generation contract
# ---------------------------------------------------------------------------


class _FailingRetriever:
    def __init__(self, error):
        self._error = error

    async def aretrieve(self, _query_bundle):
        raise self._error


def test_chat_skip_generation_maps_429_to_503_with_retry_after(client):
    class RetrievalOnlyEngine:
        _node_postprocessors = []
        _retriever = _FailingRetriever(_rate_limit_error())

    with patch("app.main.get_query_engine", return_value=RetrievalOnlyEngine()):
        response = client.post(
            "/chat", json={"query": "skip-gen-429-q", "skip_generation": True}
        )

    assert response.status_code == 503
    assert response.headers.get("retry-after") == "12"


def test_chat_skip_generation_maps_permanent_4xx_to_502(client):
    class RetrievalOnlyEngine:
        _node_postprocessors = []
        _retriever = _FailingRetriever(_forbidden_error())

    with patch("app.main.get_query_engine", return_value=RetrievalOnlyEngine()):
        response = client.post(
            "/chat", json={"query": "skip-gen-403-q", "skip_generation": True}
        )

    assert response.status_code == 502

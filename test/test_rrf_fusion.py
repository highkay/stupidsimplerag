"""Tests for the optional Reciprocal Rank Fusion (RRF) hybrid fusion mode."""

import pytest
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQueryResult

from app import core


def _node(node_id: str) -> TextNode:
    return TextNode(id_=node_id, text=f"text-{node_id}")


def _result(pairs) -> VectorStoreQueryResult:
    """Build a VectorStoreQueryResult from [(node, similarity), ...]."""
    nodes = [pair[0] for pair in pairs]
    similarities = [pair[1] for pair in pairs]
    return VectorStoreQueryResult(
        nodes=nodes,
        similarities=similarities,
        ids=[node.node_id for node in nodes],
    )


def test_rrf_rank_based_fusion():
    # dense: a rank 1, x rank 2
    dense = _result([(_node("a"), 0.95), (_node("x"), 0.90)])
    # sparse: a rank 1, 48 fillers, x rank 50
    sparse_pairs = [(_node("a"), 0.99)]
    sparse_pairs += [
        (_node(f"f{i}"), 0.98 - 0.01 * i) for i in range(48)
    ]
    sparse_pairs.append((_node("x"), 0.5))
    sparse = _result(sparse_pairs)

    fused = core.rrf_fusion(dense, sparse, alpha=0.5, top_k=10)

    k = core.RRF_K
    expected_a = 1.0 / (k + 1) + 1.0 / (k + 1)  # rank 1 in both lists
    expected_x = 1.0 / (k + 2) + 1.0 / (k + 50)  # rank 2 dense, rank 50 sparse

    assert fused.ids == ["a", "x"] + [f"f{i}" for i in range(48)][: len(fused.ids) - 2]
    assert fused.similarities[0] == pytest.approx(expected_a)
    assert fused.similarities[1] == pytest.approx(expected_x)
    # node ranked #1 in both lists beats a node ranked #1 in dense only / #50 in sparse
    assert fused.similarities[0] > fused.similarities[1]
    assert fused.nodes[0].node_id == "a"
    assert fused.nodes[1].node_id == "x"


def test_rrf_single_list_rank_contribution():
    # A node missing from one list contributes nothing (no RRF term from that list).
    dense = _result([(_node("a"), 0.9), (_node("b"), 0.8)])
    sparse = _result([(_node("b"), 0.9)])

    fused = core.rrf_fusion(dense, sparse, top_k=10)

    k = core.RRF_K
    # dense ranks: a=1, b=2; sparse ranks: b=1. a has no sparse term.
    assert fused.similarities == pytest.approx(
        [1.0 / (k + 2) + 1.0 / (k + 1), 1.0 / (k + 1)]
    )
    assert fused.ids == ["b", "a"]


def test_rrf_empty_handling():
    dense = _result([(_node("a"), 0.9)])
    sparse = _result([(_node("b"), 0.8)])
    empty = VectorStoreQueryResult(nodes=None, similarities=None, ids=None)
    empty_list = VectorStoreQueryResult(nodes=[], similarities=[], ids=[])

    # both empty -> empty result
    result = core.rrf_fusion(empty, empty, top_k=10)
    assert result.nodes is None
    assert result.similarities is None
    assert result.ids is None

    # sparse empty -> dense unchanged (same object)
    assert core.rrf_fusion(dense, empty, top_k=10) is dense
    assert core.rrf_fusion(dense, empty_list, top_k=10) is dense

    # dense empty -> sparse unchanged (same object)
    assert core.rrf_fusion(empty, sparse, top_k=10) is sparse
    assert core.rrf_fusion(empty_list, sparse, top_k=10) is sparse


def test_rrf_top_k_truncation():
    dense = _result([(_node(f"d{i}"), 1.0 - 0.1 * i) for i in range(10)])
    sparse = _result([(_node(f"s{i}"), 1.0 - 0.1 * i) for i in range(10)])

    fused = core.rrf_fusion(dense, sparse, top_k=5)

    assert len(fused.nodes) == 5
    assert len(fused.similarities) == 5
    assert len(fused.ids) == 5


def test_fusion_mode_default_and_opt_in(monkeypatch):
    # default: relative_score mode -> helper returns None (adapter keeps min-max fusion)
    monkeypatch.delenv("HYBRID_FUSION_MODE", raising=False)
    monkeypatch.setattr(core, "HYBRID_FUSION_MODE", "relative_score")
    assert core._resolve_hybrid_fusion_fn() is None

    # opt-in: rrf mode -> helper returns rrf_fusion
    monkeypatch.setenv("HYBRID_FUSION_MODE", "rrf")
    assert core._resolve_hybrid_fusion_fn() is core.rrf_fusion

    # case-insensitive opt-in
    monkeypatch.setenv("HYBRID_FUSION_MODE", "  RRF ")
    assert core._resolve_hybrid_fusion_fn() is core.rrf_fusion

    # unknown value falls back to None
    monkeypatch.setenv("HYBRID_FUSION_MODE", "something_else")
    assert core._resolve_hybrid_fusion_fn() is None

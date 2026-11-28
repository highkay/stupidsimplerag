"""Replacement/cleanup contract for force_update re-ingest (D7/D8/D11/D12/D15/D16)."""

import asyncio
import hashlib
import logging
from unittest.mock import AsyncMock, patch

import pytest
from llama_index.core.schema import TextNode

import app.core as core
import app.main as main_module
from app.ingest import PIPELINE_VERSION, compute_doc_hash


def _chunk_id(doc_hash: str, scope, chunk_index: int) -> str:
    """Production node id: md5("<doc_hash>|<scope>_<chunk_index>")."""
    return hashlib.md5(f"{doc_hash}|{scope or ''}_{chunk_index}".encode()).hexdigest()


def _state(
    *,
    doc_hashes: set[str],
    chunks_by_hash: dict[str, set[int]] | None = None,
    pipeline_versions: set | None = None,
) -> core.DocPipelineState:
    by_hash = {h: set(indices) for h, indices in (chunks_by_hash or {}).items()}
    return core.DocPipelineState(
        doc_hashes=set(doc_hashes),
        chunk_indices={index for indices in by_hash.values() for index in indices},
        pipeline_versions=set(
            pipeline_versions if pipeline_versions is not None else {PIPELINE_VERSION}
        ),
        chunks_by_hash=by_hash,
    )


def _node(filename: str, doc_hash: str, chunk_index: int, scope=None) -> TextNode:
    node = TextNode(
        text=f"chunk-{chunk_index}",
        metadata={
            "filename": filename,
            "doc_hash": doc_hash,
            "chunk_index": chunk_index,
        },
    )
    node.id_ = _chunk_id(doc_hash, scope, chunk_index)
    return node


@pytest.fixture
def _app_log_records(caplog):
    """app.* loggers do not propagate; attach caplog to app.main directly."""
    app_logger = logging.getLogger("app.main")
    app_logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        app_logger.removeHandler(caplog.handler)


def test_force_update_empty_output_removes_old_document_and_reports_error(client):
    """D7: an empty re-ingest must delete the old document and not report plain ok."""
    state = _state(doc_hashes={"old-doc-hash"}, chunks_by_hash={"old-doc-hash": {0, 1}})

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ), patch(
        "app.main.process_file", new=AsyncMock(return_value=[])
    ) as mock_process, patch(
        "app.main.insert_nodes", new=AsyncMock()
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes", new=AsyncMock(return_value=True)
    ) as mock_delete:
        response = client.post(
            "/ingest",
            files={"file": ("empty.md", b"   \n\n\t\n", "text/markdown")},
            data={"force_update": "true"},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["chunks"] == 0
    assert data["status"] == "error"
    assert "no chunks" in (data["error"] or "")
    mock_process.assert_awaited_once()
    mock_insert.assert_not_awaited()
    mock_delete.assert_awaited_once_with("empty.md", ["old-doc-hash"], scope=None)


def test_force_update_same_hash_shrink_prunes_stale_tail_chunks(client):
    """D8: W0-era N chunks -> new pipeline M < N must drop chunk_index M..N-1.

    Node ids are md5("<doc_hash>|<scope>_<chunk_index>"), so chunks 0..M-1 are
    overwritten by the insert while M..N-1 only disappear through the tail prune.
    """
    content = "shrink production document"
    doc_hash = compute_doc_hash(content)
    state = _state(
        doc_hashes={doc_hash},
        chunks_by_hash={doc_hash: {0, 1, 2, 3, 4}},
        # Different pipeline version: the force_update reuse fast path is skipped,
        # which is exactly the over-budget-band shrink case.
        pipeline_versions={PIPELINE_VERSION - 1},
    )
    new_nodes = [_node("shrink.md", doc_hash, index) for index in range(2)]
    new_ids = {node.id_ for node in new_nodes}
    old_ids = {_chunk_id(doc_hash, None, index) for index in range(5)}
    assert new_ids == {_chunk_id(doc_hash, None, 0), _chunk_id(doc_hash, None, 1)}
    assert old_ids - new_ids == {
        _chunk_id(doc_hash, None, index) for index in range(2, 5)
    }

    order: list[str] = []

    async def _snapshot(*_args, **_kwargs):
        order.append("snapshot")
        return state

    async def _insert(_nodes):
        order.append("insert")

    async def _tail_prune(*_args, **_kwargs):
        order.append("tail-prune")
        return True

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(side_effect=_snapshot)
    ), patch(
        "app.main.process_file", new=AsyncMock(return_value=new_nodes)
    ), patch(
        "app.main.insert_nodes", new=AsyncMock(side_effect=_insert)
    ), patch(
        "app.main.delete_nodes_from_chunk_index", new=AsyncMock(side_effect=_tail_prune)
    ) as mock_tail_prune, patch(
        "app.main.delete_nodes_by_doc_hashes", new=AsyncMock()
    ) as mock_hash_delete:
        response = client.post(
            "/ingest/text",
            json={"content": content, "filename": "shrink.md", "force_update": True},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ok"
    assert data["chunks"] == 2
    mock_tail_prune.assert_awaited_once_with("shrink.md", doc_hash, 2, scope=None)
    mock_hash_delete.assert_not_awaited()
    assert order == ["snapshot", "insert", "tail-prune"]


class _RecordingClient:
    def __init__(self, points=None):
        self.points = [object()] if points is None else points
        self.scroll_filters = []
        self.deleted_filters = []

    async def scroll(self, **kwargs):
        self.scroll_filters.append(kwargs["scroll_filter"])
        return self.points, None

    async def delete(self, **kwargs):
        self.deleted_filters.append(kwargs["points_selector"])
        return None


@pytest.mark.asyncio
async def test_tail_prune_filter_only_matches_chunk_index_tail(monkeypatch):
    """D8 core: the delete filter targets filename + doc_hash + scope + index >= M."""
    fake_client = _RecordingClient()
    monkeypatch.setattr(core, "_get_async_client", lambda: fake_client)
    monkeypatch.setattr(core, "_get_collection_name", lambda: "docs")

    deleted = await core.delete_nodes_from_chunk_index(
        "shrink.md", "hash-1", 2, scope="reports/x"
    )

    assert deleted is True
    assert len(fake_client.deleted_filters) == 1
    flt = fake_client.deleted_filters[0]
    conditions = {condition.key: condition for condition in flt.must}
    assert conditions["filename"].match.value == "shrink.md"
    assert conditions["doc_hash"].match.value == "hash-1"
    assert conditions["scope"].match.value == "reports/x"
    assert conditions["chunk_index"].range.gte == 2
    assert not flt.must_not


@pytest.mark.asyncio
async def test_doc_hash_delete_filter_matches_exact_old_hash_set(monkeypatch):
    """D12 core: deletion matches the snapshotted old hashes, never the filename alone."""
    fake_client = _RecordingClient()
    monkeypatch.setattr(core, "_get_async_client", lambda: fake_client)
    monkeypatch.setattr(core, "_get_collection_name", lambda: "docs")

    deleted = await core.delete_nodes_by_doc_hashes(
        "same.md", {"old-hash-b", "old-hash-a"}, scope=None
    )

    assert deleted is True
    flt = fake_client.deleted_filters[0]
    doc_hash_conditions = [
        condition for condition in flt.must if condition.key == "doc_hash"
    ]
    assert len(doc_hash_conditions) == 1
    assert doc_hash_conditions[0].match.any == ["old-hash-a", "old-hash-b"]
    filename_conditions = [
        condition for condition in flt.must if condition.key == "filename"
    ]
    assert [condition.match.value for condition in filename_conditions] == ["same.md"]


def test_file_and_text_ingest_share_doc_hash_normalization(client):
    """D11: the same content through /ingest and /ingest/text yields one doc_hash."""
    raw = "\n\n  # 标题\n\n正文段落  \n\n"
    normalized = raw.strip()
    nodes = [_node("same.md", compute_doc_hash(normalized), 0)]

    with patch(
        "app.main.adoc_exists", new=AsyncMock(return_value=False)
    ), patch(
        "app.main.process_file", new=AsyncMock(return_value=nodes)
    ) as mock_process, patch(
        "app.main.insert_nodes", new=AsyncMock()
    ):
        file_response = client.post(
            "/ingest", files={"file": ("same.md", raw.encode("utf-8"), "text/markdown")}
        )
        text_response = client.post(
            "/ingest/text", json={"content": raw, "filename": "same.md"}
        )

    assert file_response.status_code == 200, file_response.text
    assert text_response.status_code == 200, text_response.text
    file_hash = file_response.json()["doc_hash"]
    text_hash = text_response.json()["doc_hash"]
    assert file_hash == text_hash == compute_doc_hash(normalized)
    assert [call.args[1] for call in mock_process.await_args_list] == [
        normalized,
        normalized,
    ]


def test_prune_deletes_exact_old_hash_set_after_insert(client):
    """D12: snapshot old hashes before insert, delete exactly that set afterwards."""
    content = "changed replacement content"
    doc_hash = compute_doc_hash(content)
    state = _state(
        doc_hashes={"old-hash"},
        chunks_by_hash={"old-hash": {0, 1, 2}},
    )
    new_nodes = [_node("same.md", doc_hash, 0), _node("same.md", doc_hash, 1)]
    order: list[str] = []

    async def _snapshot(*_args, **_kwargs):
        order.append("snapshot")
        return state

    async def _insert(_nodes):
        order.append("insert")

    async def _delete_hashes(*_args, **_kwargs):
        order.append("delete-old-hashes")
        return True

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(side_effect=_snapshot)
    ), patch(
        "app.main.process_file", new=AsyncMock(return_value=new_nodes)
    ), patch(
        "app.main.insert_nodes", new=AsyncMock(side_effect=_insert)
    ), patch(
        "app.main.delete_nodes_by_doc_hashes", new=AsyncMock(side_effect=_delete_hashes)
    ) as mock_delete, patch(
        "app.main.delete_nodes_from_chunk_index", new=AsyncMock()
    ) as mock_tail_prune:
        response = client.post(
            "/ingest/text",
            json={"content": content, "filename": "same.md", "force_update": True},
        )

    assert response.status_code == 200, response.text
    mock_delete.assert_awaited_once_with("same.md", ["old-hash"], scope=None)
    mock_tail_prune.assert_not_awaited()
    assert order == ["snapshot", "insert", "delete-old-hashes"]


@pytest.mark.asyncio
async def test_ingest_doc_locks_are_reclaimed_after_requests_finish():
    """D15: the per-document lock entry must not leak after the last waiter leaves."""
    main_module._INGEST_DOC_LOCKS.clear()
    main_module._INGEST_DOC_LOCK_WAITERS.clear()
    main_module._INGEST_REQUEST_FUTURES.clear()
    doc_key = main_module._ingest_doc_key("same.md", None)

    async def fake_inner(
        filename: str,
        content: str,
        ingest_date: str | None,
        force_update: bool = False,
        scope: str | None = None,
        doc_hash: str | None = None,
    ):
        await asyncio.sleep(0.05)
        return main_module.IngestOutcome([], False, doc_hash or "missing-hash")

    with patch("app.main._process_and_insert_content", new=AsyncMock(side_effect=fake_inner)):
        await asyncio.gather(
            main_module._process_and_insert_content_deduped(
                "same.md", "first", "2026-05-07", force_update=True, scope=None
            ),
            main_module._process_and_insert_content_deduped(
                "same.md", "second", "2026-05-07", force_update=True, scope=None
            ),
        )

    assert doc_key not in main_module._INGEST_DOC_LOCKS
    assert doc_key not in main_module._INGEST_DOC_LOCK_WAITERS
    assert main_module._INGEST_REQUEST_FUTURES == {}


def test_prune_failure_returns_503_with_partial_write_marker(client, _app_log_records):
    """D16: a failed prune after a stored new version must not report plain ok."""
    content = "replacement version stored"
    doc_hash = compute_doc_hash(content)
    state = _state(doc_hashes={"old-hash"}, chunks_by_hash={"old-hash": {0}})
    new_nodes = [_node("partial.md", doc_hash, 0)]

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ), patch(
        "app.main.process_file", new=AsyncMock(return_value=new_nodes)
    ), patch(
        "app.main.insert_nodes", new=AsyncMock()
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes",
        new=AsyncMock(side_effect=RuntimeError("qdrant delete failed")),
    ):
        response = client.post(
            "/ingest/text",
            json={"content": content, "filename": "partial.md", "force_update": True},
        )

    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert detail["status"] == "partial_write"
    assert detail["partial_write"] is True
    mock_insert.assert_awaited_once_with(new_nodes)
    assert any(
        "partial_write=True" in record.getMessage() for record in _app_log_records.records
    )

from unittest.mock import AsyncMock, patch

import pytest

import app.core as core
from app.ingest import PIPELINE_VERSION, compute_doc_hash, process_file
from app.models import IngestResponse, LLMAnalysis


def _pipeline_state(
    *,
    doc_hash: str,
    chunk_indices: set[int],
    pipeline_versions: set,
) -> core.DocPipelineState:
    return core.DocPipelineState(
        doc_hashes={doc_hash},
        chunk_indices=set(chunk_indices),
        pipeline_versions=set(pipeline_versions),
        chunks_by_hash={doc_hash: set(chunk_indices)},
    )


def _post_force_update(client, content: str, filename: str):
    return client.post(
        "/ingest/text",
        json={"content": content, "filename": filename, "force_update": True},
    )


def test_force_update_reuses_complete_versioned_document(client):
    content = "unchanged production note"
    doc_hash = compute_doc_hash(content)
    state = _pipeline_state(
        doc_hash=doc_hash,
        chunk_indices={0, 1, 2},
        pipeline_versions={PIPELINE_VERSION},
    )

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ) as mock_state, patch(
        "app.ingest.analyze_document", new=AsyncMock()
    ) as mock_analyze, patch(
        "app.main.insert_nodes", new=AsyncMock()
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_filename", new=AsyncMock()
    ) as mock_delete:
        response = _post_force_update(client, content, "reuse.md")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["reused"] is True
    assert data["chunks"] == 3
    assert data["doc_hash"] == doc_hash
    assert data["filename"] == "reuse.md"
    assert data["scope"] is None
    mock_state.assert_awaited_once_with("reuse.md", scope=None)
    mock_analyze.assert_not_awaited()
    mock_insert.assert_not_awaited()
    mock_delete.assert_not_awaited()


def test_force_update_recomputes_when_existing_chunks_have_no_pipeline_version(
    client, monkeypatch
):
    monkeypatch.setattr("app.ingest.acount_embedding_input_tokens", AsyncMock(return_value=None))
    content = "legacy document body"
    doc_hash = compute_doc_hash(content)
    state = _pipeline_state(
        doc_hash=doc_hash,
        chunk_indices={0},
        pipeline_versions={None},
    )

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ), patch(
        "app.ingest.analyze_document",
        new=AsyncMock(return_value=LLMAnalysis(summary="legacy", keywords=["legacy"])),
    ) as mock_analyze, patch(
        "app.main.insert_nodes", new=AsyncMock()
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes", new=AsyncMock()
    ) as mock_hash_delete, patch(
        "app.main.delete_nodes_from_chunk_index", new=AsyncMock()
    ) as mock_tail_prune:
        response = _post_force_update(client, content, "legacy.md")

    assert response.status_code == 200
    data = response.json()
    assert data["reused"] is False
    assert data["chunks"] >= 1
    mock_analyze.assert_awaited_once()
    mock_insert.assert_awaited_once()
    # Same doc_hash with enough chunks: the insert overwrites everything,
    # so neither an old-hash delete nor a tail prune is needed.
    mock_hash_delete.assert_not_awaited()
    mock_tail_prune.assert_not_awaited()


def test_force_update_recomputes_when_chunk_indices_have_gap(client, monkeypatch):
    monkeypatch.setattr("app.ingest.acount_embedding_input_tokens", AsyncMock(return_value=None))
    content = "incomplete chunk set"
    doc_hash = compute_doc_hash(content)
    state = _pipeline_state(
        doc_hash=doc_hash,
        chunk_indices={0, 2},
        pipeline_versions={PIPELINE_VERSION},
    )

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ), patch(
        "app.ingest.analyze_document",
        new=AsyncMock(return_value=LLMAnalysis(summary="gap", keywords=["gap"])),
    ) as mock_analyze, patch(
        "app.main.insert_nodes", new=AsyncMock()
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes", new=AsyncMock()
    ) as mock_hash_delete, patch(
        "app.main.delete_nodes_from_chunk_index", new=AsyncMock()
    ) as mock_tail_prune:
        response = _post_force_update(client, content, "gap.md")

    assert response.status_code == 200
    data = response.json()
    assert data["reused"] is False
    mock_analyze.assert_awaited_once()
    mock_insert.assert_awaited_once()
    mock_hash_delete.assert_not_awaited()
    # The old chunk 2 is stale once the rewrite produces fewer chunks.
    mock_tail_prune.assert_awaited_once_with(
        "gap.md", doc_hash, data["chunks"], scope=None
    )


def test_force_update_recomputes_and_prunes_when_doc_hash_differs(
    client, monkeypatch
):
    monkeypatch.setattr("app.ingest.acount_embedding_input_tokens", AsyncMock(return_value=None))
    content = "changed document body"
    doc_hash = compute_doc_hash(content)
    state = _pipeline_state(
        doc_hash="older-doc-hash",
        chunk_indices={0, 1, 2},
        pipeline_versions={PIPELINE_VERSION},
    )

    with patch(
        "app.main.get_doc_pipeline_state", new=AsyncMock(return_value=state)
    ), patch(
        "app.ingest.analyze_document",
        new=AsyncMock(return_value=LLMAnalysis(summary="changed", keywords=["changed"])),
    ) as mock_analyze, patch(
        "app.main.insert_nodes", new=AsyncMock()
    ) as mock_insert, patch(
        "app.main.delete_nodes_by_doc_hashes", new=AsyncMock()
    ) as mock_delete:
        response = _post_force_update(client, content, "changed.md")

    assert response.status_code == 200
    data = response.json()
    assert data["reused"] is False
    mock_analyze.assert_awaited_once()
    mock_insert.assert_awaited_once()
    mock_delete.assert_awaited_once_with(
        "changed.md", ["older-doc-hash"], scope=None
    )


def test_ingest_response_reused_defaults_false():
    response = IngestResponse(status="ok", chunks=2, filename="default.md")
    assert response.reused is False


@pytest.mark.asyncio
async def test_process_file_writes_pipeline_version(monkeypatch):
    monkeypatch.setattr("app.ingest.acount_embedding_input_tokens", AsyncMock(return_value=None))

    with patch(
        "app.ingest.analyze_document",
        new=AsyncMock(return_value=LLMAnalysis(summary="versioned", keywords=["v"])),
    ):
        nodes = await process_file(
            "pipeline-version.md",
            "# 标题\n\n正文内容。",
            ingest_date="2026-05-07",
            doc_hash="pipeline-version-hash",
        )

    assert nodes
    assert {node.metadata["pipeline_version"] for node in nodes} == {
        PIPELINE_VERSION
    }


class _FakePoint:
    def __init__(self, payload: dict):
        self.payload = payload


class _FakeScrollClient:
    def __init__(self, pages: list[list[_FakePoint]]):
        self.pages = pages
        self.calls: list[dict] = []

    async def scroll(self, **kwargs):
        self.calls.append(kwargs)
        index = 0 if kwargs.get("offset") is None else kwargs["offset"]
        next_offset = index + 1 if index + 1 < len(self.pages) else None
        return self.pages[index], next_offset


@pytest.mark.asyncio
async def test_get_doc_pipeline_state_collects_full_scoped_snapshot(monkeypatch):
    pages = [
        [_FakePoint({"doc_hash": "h", "chunk_index": 0, "pipeline_version": 1})],
        [
            _FakePoint({"doc_hash": "h", "chunk_index": 1, "pipeline_version": 1}),
            _FakePoint({"doc_hash": "h", "chunk_index": 2, "pipeline_version": 1}),
        ],
    ]
    fake_client = _FakeScrollClient(pages)
    monkeypatch.setattr(core, "_get_async_client", lambda: fake_client)
    monkeypatch.setattr(core, "_get_collection_name", lambda: "docs")

    state = await core.get_doc_pipeline_state("scoped.md", scope="reports")

    assert state is not None
    assert state.doc_hashes == {"h"}
    assert state.chunk_indices == {0, 1, 2}
    assert state.pipeline_versions == {1}
    assert state.complete is True
    assert fake_client.calls[0]["with_payload"] == [
        "doc_hash",
        "chunk_index",
        "pipeline_version",
    ]
    assert fake_client.calls[1]["offset"] == 1


@pytest.mark.asyncio
async def test_get_doc_pipeline_state_reports_chunk_gap(monkeypatch):
    fake_client = _FakeScrollClient(
        [
            [
                _FakePoint({"doc_hash": "h", "chunk_index": 0, "pipeline_version": 1}),
                _FakePoint({"doc_hash": "h", "chunk_index": 2, "pipeline_version": 1}),
            ]
        ]
    )
    monkeypatch.setattr(core, "_get_async_client", lambda: fake_client)
    monkeypatch.setattr(core, "_get_collection_name", lambda: "docs")

    state = await core.get_doc_pipeline_state("gapped.md", scope=None)

    assert state is not None
    assert state.complete is False

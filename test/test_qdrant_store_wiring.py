"""First-use Qdrant init must wire the module-level client caches.

Regression for the 29abf4e production rollback: ``_build_qdrant_store()``'s inner
``_create_store()`` assigned ``_QDRANT_CLIENT_CACHE`` / ``_QDRANT_ASYNC_CLIENT_CACHE``
without its own ``global`` declaration, so both module caches stayed ``None`` and
``_get_async_client()`` raised RuntimeError on every call (all /grounding/query,
/documents, /ingest paths).

The pre-existing suite was blind to this because ``test_qdrant_isolation.py`` injects
fake clients **directly into the cache globals**, bypassing the real init chain.
These tests instead patch the Qdrant *client constructors* at the ``app.core`` import
boundary and drive the public first-use entry points, so a broken assignment scope
cannot be hidden by the fixture.
"""

from types import SimpleNamespace

import pytest

from app import core

TEST_COLLECTION = "test-stupidsimplerag"
DENSE_VECTOR_NAME = "text-dense"


def _collection_info() -> SimpleNamespace:
    """Collection info shaped like qdrant_client's, with every declared index present."""
    params = SimpleNamespace(
        vectors={DENSE_VECTOR_NAME: SimpleNamespace(size=8, distance="Cosine")},
        sparse_vectors={core.DEFAULT_SPARSE_VECTOR_NAME: SimpleNamespace()},
    )
    return SimpleNamespace(
        payload_schema={name: SimpleNamespace() for name, _ in core._PAYLOAD_INDEX_SPECS},
        config=SimpleNamespace(params=params),
    )


class FakeQdrantClient:
    """Sync client stand-in; records constructor kwargs and index creation."""

    instances: list["FakeQdrantClient"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.created_indexes: list[str] = []
        type(self).instances.append(self)

    def collection_exists(self, collection_name: str) -> bool:
        return True

    def get_collection(self, collection_name: str) -> SimpleNamespace:
        return _collection_info()

    def create_payload_index(self, **kwargs) -> None:
        self.created_indexes.append(kwargs["field_name"])


class FakeAsyncQdrantClient:
    """Async client stand-in; scroll returns an empty page so adoc_exists is False."""

    instances: list["FakeAsyncQdrantClient"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.scroll_calls: list[dict] = []
        type(self).instances.append(self)

    async def scroll(self, **kwargs):
        self.scroll_calls.append(kwargs)
        return [], None


@pytest.fixture
def fake_qdrant(monkeypatch):
    """Patch the client constructors (not the cache globals) and reset first-use state."""
    FakeQdrantClient.instances = []
    FakeAsyncQdrantClient.instances = []
    monkeypatch.setattr(core, "QdrantClient", FakeQdrantClient)
    monkeypatch.setattr(core, "AsyncQdrantClient", FakeAsyncQdrantClient)
    # Avoid downloading the BM42 sparse model; the wiring under test does not need it.
    monkeypatch.setattr(
        core, "fastembed_sparse_encoder", lambda **kwargs: (lambda texts: ([], []))
    )
    monkeypatch.setattr(core, "_VECTOR_STORE", None)
    monkeypatch.setattr(core, "_INDEX_CACHE", None)
    monkeypatch.setattr(core, "_QDRANT_CLIENT_CACHE", None)
    monkeypatch.setattr(core, "_QDRANT_ASYNC_CLIENT_CACHE", None)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("QDRANT_HOST", "127.0.0.1")
    monkeypatch.setenv("QDRANT_PORT", "1")
    monkeypatch.setenv("COLLECTION_NAME", TEST_COLLECTION)
    return SimpleNamespace(sync=FakeQdrantClient, async_=FakeAsyncQdrantClient)


@pytest.mark.asyncio
async def test_async_client_getter_after_first_use_init(fake_qdrant):
    """The production-fatal path: _get_async_client() must not raise after init."""
    assert core._QDRANT_ASYNC_CLIENT_CACHE is None

    async_client = core._get_async_client()

    assert isinstance(async_client, fake_qdrant.async_)
    assert async_client is fake_qdrant.async_.instances[0]
    # The wiring itself, not just the returned store.
    assert core._QDRANT_ASYNC_CLIENT_CACHE is async_client
    assert core._QDRANT_CLIENT_CACHE is fake_qdrant.sync.instances[0]
    assert core._QDRANT_CLIENT_CACHE is not None


@pytest.mark.asyncio
async def test_vector_store_build_preserves_sync_and_async_caches(fake_qdrant):
    """_get_vector_store() alone must wire both caches and use the resolved collection."""
    store = core._get_vector_store()

    assert store.collection_name == TEST_COLLECTION
    assert core._QDRANT_CLIENT_CACHE is fake_qdrant.sync.instances[0]
    assert core._QDRANT_ASYNC_CLIENT_CACHE is fake_qdrant.async_.instances[0]
    # The async client must belong to the same Qdrant endpoint as the sync client.
    assert (
        fake_qdrant.async_.instances[0].kwargs["port"]
        == fake_qdrant.sync.instances[0].kwargs["port"]
    )


@pytest.mark.asyncio
async def test_adoc_exists_works_against_wired_client(fake_qdrant):
    """adoc_exists (every /ingest entry point's dedupe path) must reach the fake."""
    assert await core.adoc_exists("0123456789abcdef") is False

    async_client = fake_qdrant.async_.instances[0]
    assert async_client.scroll_calls, "adoc_exists must query through the wired async client"
    assert async_client.scroll_calls[0]["collection_name"] == TEST_COLLECTION

"""Importing the app must not require a live Qdrant instance."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from app import core

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNREACHABLE_HOST = "127.0.0.1"
UNREACHABLE_PORT = "1"
TEST_COLLECTION = "test-stupidsimplerag"


def _unreachable_qdrant_env() -> dict:
    env = os.environ.copy()
    env["QDRANT_HOST"] = UNREACHABLE_HOST
    env["QDRANT_PORT"] = UNREACHABLE_PORT
    env["COLLECTION_NAME"] = TEST_COLLECTION
    env["QDRANT_CLIENT_TIMEOUT"] = "1"
    env.pop("QDRANT_URL", None)
    env.pop("QDRANT_TEST_URL", None)
    return env


def test_conftest_forces_isolation_env():
    assert os.environ["QDRANT_HOST"] == UNREACHABLE_HOST
    assert os.environ["QDRANT_PORT"] == UNREACHABLE_PORT
    assert os.environ["COLLECTION_NAME"] == TEST_COLLECTION
    if not os.getenv("QDRANT_TEST_URL"):
        assert "QDRANT_URL" not in os.environ


def test_import_app_main_needs_no_live_qdrant():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.main; print('IMPORT_OK', app.main.app.title)",
        ],
        cwd=PROJECT_ROOT,
        env=_unreachable_qdrant_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK" in result.stdout


def test_lazy_store_accessor_caches_first_result(monkeypatch):
    sentinel = object()
    calls = []

    def fake_build():
        calls.append(1)
        return sentinel

    monkeypatch.setattr(core, "_VECTOR_STORE", None)
    monkeypatch.setattr(core, "_build_qdrant_store", fake_build)

    assert core._get_vector_store() is sentinel
    assert core._get_vector_store() is sentinel
    assert len(calls) == 1


def test_async_client_and_collection_getters_initialize_lazily(monkeypatch):
    class FakeStore:
        collection_name = TEST_COLLECTION

    fake_sync = object()
    fake_async = object()

    def fake_build():
        core._QDRANT_CLIENT_CACHE = fake_sync
        core._QDRANT_ASYNC_CLIENT_CACHE = fake_async
        return FakeStore()

    monkeypatch.setattr(core, "_VECTOR_STORE", None)
    monkeypatch.setattr(core, "_QDRANT_CLIENT_CACHE", None)
    monkeypatch.setattr(core, "_QDRANT_ASYNC_CLIENT_CACHE", None)
    monkeypatch.setattr(core, "_build_qdrant_store", fake_build)

    assert core._get_async_client() is fake_async
    assert core._get_collection_name() == TEST_COLLECTION


def test_lazy_store_accessor_raises_clean_error_on_unreachable_host(monkeypatch):
    from qdrant_client.http.exceptions import ResponseHandlingException

    monkeypatch.setattr(core, "_VECTOR_STORE", None)
    monkeypatch.setattr(core, "_QDRANT_CLIENT_CACHE", None)
    monkeypatch.setattr(core, "_QDRANT_ASYNC_CLIENT_CACHE", None)
    monkeypatch.setenv("QDRANT_HOST", UNREACHABLE_HOST)
    monkeypatch.setenv("QDRANT_PORT", UNREACHABLE_PORT)
    monkeypatch.setenv("COLLECTION_NAME", TEST_COLLECTION)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("QDRANT_CLIENT_TIMEOUT", "1")

    with pytest.raises(
        (ResponseHandlingException, ConnectionError, OSError, TimeoutError)
    ):
        core._get_vector_store()
    assert core._VECTOR_STORE is None

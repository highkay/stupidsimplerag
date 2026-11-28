"""Payload index ensure: 失败可见 + 已存在索引不被降级重建。"""

import logging
from types import SimpleNamespace

import pytest
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core import _PAYLOAD_INDEX_SPECS, _ensure_payload_indexes

LOGGER_NAME = "app.core"


@pytest.fixture(autouse=True)
def _capture_app_core_logs(caplog):
    """app.* loggers do not propagate (loguru intercept); attach caplog directly."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        logger.removeHandler(caplog.handler)


class FakeQdrantClient:
    def __init__(
        self,
        existing: dict | None = None,
        create_error: Exception | None = None,
        get_collection_error: Exception | None = None,
    ) -> None:
        self.existing = existing or {}
        self.create_error = create_error
        self.get_collection_error = get_collection_error
        self.created: list[str] = []

    def get_collection(self, _collection_name: str) -> SimpleNamespace:
        if self.get_collection_error is not None:
            raise self.get_collection_error
        return SimpleNamespace(payload_schema=self.existing)

    def create_payload_index(self, **kwargs) -> None:
        if self.create_error is not None:
            raise self.create_error
        self.created.append(kwargs["field_name"])


def test_declared_index_specs_cover_five_fields():
    assert _PAYLOAD_INDEX_SPECS == (
        ("date_numeric", qmodels.PayloadSchemaType.INTEGER),
        ("doc_hash", qmodels.PayloadSchemaType.KEYWORD),
        ("scope", qmodels.PayloadSchemaType.KEYWORD),
        ("filename", qmodels.PayloadSchemaType.KEYWORD),
        ("keyword_list", qmodels.PayloadSchemaType.KEYWORD),
    )


def test_create_failure_logs_warning_without_raising(caplog):
    client = FakeQdrantClient(create_error=RuntimeError("index-create-boom"))

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _ensure_payload_indexes(client, "demo")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "create failure must be visible as a WARNING"
    assert any("index-create-boom" in r.getMessage() for r in warnings)


def test_existing_index_is_kept_and_missing_one_created(caplog):
    # 生产 v2 的 filename 索引是手工建的 prefix:true；配置不同也必须原样保留。
    client = FakeQdrantClient(
        existing={
            "date_numeric": object(),
            "doc_hash": object(),
            "scope": object(),
            "filename": SimpleNamespace(params={"prefix": True}),
        }
    )

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        _ensure_payload_indexes(client, "demo")

    assert client.created == ["keyword_list"]
    assert any(
        "payload index present" in r.getMessage() and "filename" in r.getMessage()
        for r in caplog.records
    )


def test_conflict_409_logs_warning_without_raising(caplog):
    conflict = UnexpectedResponse(409, "Conflict", b"already exists", {})
    client = FakeQdrantClient(create_error=conflict)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _ensure_payload_indexes(client, "demo")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "409 must be visible as a WARNING"
    assert all("Conflict" in r.getMessage() for r in warnings)


def test_listing_failure_logs_warning_and_skips_creation(caplog):
    client = FakeQdrantClient(
        get_collection_error=RuntimeError("list-indexes-boom")
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _ensure_payload_indexes(client, "demo")

    assert client.created == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("list-indexes-boom" in r.getMessage() for r in warnings)

import asyncio
import datetime
import hashlib
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import httpx
from cachetools import TTLCache
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from llama_index.core import QueryBundle
from llama_index.core.schema import TextNode
from app.core import (
    DocPipelineState,
    adoc_exists,
    get_doc_pipeline_state,
    get_engine_rerank_degraded,
    run_grounding_query,
    get_collection_metrics,
    get_query_engine,
    insert_nodes,
    delete_nodes_by_doc_hashes,
    delete_nodes_by_filename,
    delete_nodes_from_chunk_index,
    list_all_documents,
    perform_hierarchical_search,
    shutdown_resources,
)
from app.ingest import (
    DocumentAnalysisError,
    PIPELINE_VERSION,
    compute_doc_hash,
    process_file,
)
from app.models import (
    GroundingRequest,
    GroundingResponse,
    ChatRequest,
    ChatResponse,
    IngestResponse,
    SourceItem,
    TextIngestRequest,
    DocumentInfo,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)

from app.openai_utils import (
    EmptyLLMResponseError,
    LLMPoolExhaustedError,
    get_llm_model_summary,
    is_permanent_exception,
    is_retryable_exception,
)
from app.time_utils import APP_TIMEZONE, datetime_from_epoch, now_in_app_tz
from app.utils import get_node_metadata


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        CACHE.clear()
        await shutdown_resources()


app = FastAPI(title="Finance RAG Engine", lifespan=lifespan)
CACHE = TTLCache(maxsize=1000, ttl=3600)
BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

logger = logging.getLogger(__name__)
BATCH_INGEST_CONCURRENCY = max(1, int(os.getenv("BATCH_INGEST_CONCURRENCY", "4")))
MAX_BATCH_FILES = max(1, int(os.getenv("BATCH_MAX_FILES", "20")))
DOCUMENT_UI_DEFAULT_LIMIT = 100
DOCUMENT_UI_MAX_LIMIT = 200
INSERT_MAX_RETRIES = max(1, int(os.getenv("INGEST_INSERT_MAX_RETRIES", "3")))
INSERT_RETRY_BACKOFF = float(os.getenv("INGEST_INSERT_RETRY_BACKOFF", "2.0"))
QUERY_MAX_RETRIES = max(1, int(os.getenv("QUERY_MAX_RETRIES", "3")))
QUERY_RETRY_BACKOFF = float(os.getenv("QUERY_RETRY_BACKOFF", "2.0"))
_INGEST_DOC_LOCKS: Dict[str, asyncio.Lock] = {}
_INGEST_DOC_LOCK_WAITERS: Dict[str, int] = {}
_INGEST_REQUEST_FUTURES: Dict[str, asyncio.Future] = {}


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}


def _log_query_retry(retry_state: RetryCallState) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    sleep = retry_state.next_action.sleep if retry_state.next_action else 0
    logger.warning(
        "Query attempt %d/%d failed: %s -- retrying in %.1fs",
        retry_state.attempt_number,
        QUERY_MAX_RETRIES,
        exc,
        sleep,
    )


def _llm_upstream_http_exception(exc: Exception) -> HTTPException:
    """Map a terminal LLM upstream error to the correct HTTP status.

    Transient upstream trouble (429/5xx/timeout) -> 503 so callers retry;
    permanent config/auth errors (400/401/403) -> 502 so callers do not.
    """
    if is_retryable_exception(exc) or isinstance(
        exc, (APITimeoutError, APIConnectionError, EmptyLLMResponseError)
    ):
        headers = None
        response = getattr(exc, "response", None)
        response_headers = getattr(response, "headers", None)
        retry_after = response_headers.get("retry-after") if response_headers else None
        if retry_after:
            headers = {"Retry-After": retry_after}
        return HTTPException(
            status_code=503,
            detail="LLM upstream temporarily unavailable; please retry later",
            headers=headers,
        )
    if isinstance(exc, APIStatusError) or is_permanent_exception(exc):
        status = int(getattr(exc, "status_code", 0) or 0)
        return HTTPException(
            status_code=502,
            detail=f"LLM upstream configuration error (status {status}); not retryable",
        )
    return HTTPException(status_code=500, detail=str(exc))


def _is_transient_infra_error(exc: BaseException) -> bool:
    """Classify storage/embedding transport faults that can clear on retry.

    Qdrant and the embedding gateway fail independently of the LLM pool. Once
    their own retry budgets are exhausted these faults must surface as a
    retryable 503, not as an unclassified 500.
    """
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.ReadError,
            httpx.RemoteProtocolError,
            asyncio.TimeoutError,
            TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = int(getattr(exc.response, "status_code", 0) or 0)
        return status == 429 or status >= 500
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    try:
        from qdrant_client.http.exceptions import (
            ResponseHandlingException,
            UnexpectedResponse,
        )

        if isinstance(exc, ResponseHandlingException):
            return True
        if isinstance(exc, UnexpectedResponse):
            status = int(getattr(exc, "status_code", 0) or 0)
            return status == 429 or status >= 500
    except ImportError:
        return False
    return False


def _raise_if_transient_infra(exc: Exception) -> None:
    """Surface a terminal storage/embedding fault as a retryable 503.

    No Retry-After is emitted: the backend supplied no retry hint.
    """
    if not _is_transient_infra_error(exc):
        return
    logger.warning("Transient storage/embedding failure: %s", exc)
    raise HTTPException(
        status_code=503,
        detail="Storage or embedding backend temporarily unavailable; please retry later",
    ) from exc


def _is_transient_query_error(exc: BaseException) -> bool:
    """Retry only genuinely transient network errors.

    Non-transient failures (LLM pool exhaustion, empty LLM content, JSON
    parse errors, ...) must re-raise immediately: re-running the entire
    expensive pipeline (retrieval + rerank + generation) cannot recover from
    them and multiplies end-to-end latency (18-204s production spikes).
    """
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ReadTimeout,
            httpx.PoolTimeout,
            httpx.TimeoutException,
            asyncio.TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, (LLMPoolExhaustedError, EmptyLLMResponseError)):
        return False
    # Lazy check for openai's APIConnectionError to avoid a hard import coupling.
    try:
        from openai import APIConnectionError

        if isinstance(exc, APIConnectionError):
            return True
    except ImportError:
        pass
    return False


def _clear_query_cache(reason: str) -> None:
    CACHE.clear()
    logger.debug("Cleared global query cache: %s", reason)


def _cache_key(body: ChatRequest) -> str:
    raw = json.dumps(
        {
            "query": body.query,
            "start_date": body.start_date or "",
            "end_date": body.end_date or "",
            "filename": body.filename or "",
            "filename_contains": body.filename_contains or "",
            "keywords_any": sorted(body.keywords_any or []),
            "keywords_all": sorted(body.keywords_all or []),
            "skip_rerank": bool(body.skip_rerank),
            "skip_generation": bool(body.skip_generation),
            "scope": body.scope or "",
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.md5(raw.encode()).hexdigest()


def _normalize_scope(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _parse_epoch_date(raw: str) -> Optional[str]:
    try:
        ts = float(raw)
    except (TypeError, ValueError):
        return None
    if ts >= 100_000_000_000:  # handle ms timestamps
        ts /= 1000.0
    try:
        dt = datetime_from_epoch(ts)
    except (OverflowError, OSError, ValueError):
        return None
    return dt.date().isoformat()


def _parse_iso_date(raw: str) -> Optional[str]:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    # Replace trailing Z with +00:00 for fromisoformat compatibility
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=APP_TIMEZONE)
    else:
        dt = dt.astimezone(APP_TIMEZONE)
    return dt.date().isoformat()


def _extract_date_header(header_value: Optional[str], filename: str) -> Optional[str]:
    if not header_value:
        return None
    date_str = _parse_epoch_date(header_value) or _parse_iso_date(header_value)
    if not date_str:
        logger.warning(
            "Failed to parse X-File-Mtime header=%r for file=%s",
            header_value,
            filename,
        )
    else:
        logger.debug(
            "Resolved ingest date %s from file timestamp header for %s",
            date_str,
            filename,
        )
    return date_str


def _extract_upload_date(upload: UploadFile) -> Optional[str]:
    if not upload:
        return None
    return _extract_date_header(upload.headers.get("x-file-mtime"), upload.filename)


def _ingest_doc_key(filename: str, scope: Optional[str]) -> str:
    return f"{filename}|{_normalize_scope(scope) or ''}"


@asynccontextmanager
async def _ingest_doc_lock(doc_key: str):
    """Serialize one ``(filename, scope)`` document without leaking lock entries.

    Waiters are counted before they block, so the last one to leave removes the
    per-document entry. Without this the dict grows with every document ever
    ingested.
    """
    _INGEST_DOC_LOCK_WAITERS[doc_key] = _INGEST_DOC_LOCK_WAITERS.get(doc_key, 0) + 1
    lock = _INGEST_DOC_LOCKS.get(doc_key)
    if lock is None:
        lock = asyncio.Lock()
        _INGEST_DOC_LOCKS[doc_key] = lock
    try:
        async with lock:
            yield
    finally:
        remaining = _INGEST_DOC_LOCK_WAITERS.get(doc_key, 1) - 1
        if remaining > 0:
            _INGEST_DOC_LOCK_WAITERS[doc_key] = remaining
        else:
            _INGEST_DOC_LOCK_WAITERS.pop(doc_key, None)
            if _INGEST_DOC_LOCKS.get(doc_key) is lock:
                _INGEST_DOC_LOCKS.pop(doc_key, None)


def _ingest_request_key(
    filename: str,
    *,
    scope: Optional[str],
    doc_hash: str,
    ingest_date: Optional[str],
    force_update: bool,
) -> str:
    return "|".join(
        [
            _ingest_doc_key(filename, scope),
            doc_hash,
            ingest_date or "",
            "force" if force_update else "normal",
        ]
    )


def _decode_upload_bytes(raw_bytes: Optional[bytes], filename: str) -> str:
    data = raw_bytes or b""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        logger.error(
            "Failed to decode upload file=%s byte_len=%d: %s",
            filename,
            len(data),
            exc,
        )
        raise HTTPException(
            status_code=400,
            detail=f"File {filename} must be UTF-8 encoded before uploading.",
        ) from exc


def _parse_keywords(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    values = [item.strip() for item in raw.split(",")]
    cleaned = [value for value in values if value]
    return cleaned or None


def _parse_bool(raw: Optional[str]) -> bool:
    if raw is None:
        return False
    value = str(raw).strip().lower()
    return value in ("1", "true", "on", "yes")


def _clamp_document_limit(raw: Optional[int]) -> int:
    try:
        value = int(raw or DOCUMENT_UI_DEFAULT_LIMIT)
    except (TypeError, ValueError):
        value = DOCUMENT_UI_DEFAULT_LIMIT
    return max(1, min(value, DOCUMENT_UI_MAX_LIMIT))


def _split_compact_values(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    values = [item.strip() for item in re.split(r"[,，;；、\t]+", raw) if item.strip()]
    deduped: List[str] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def _parse_grounding_candidates(raw: Optional[str]) -> List[dict]:
    if not raw:
        return []

    parsed: List[dict] = []
    for line in raw.splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue

        parts = [part.strip() for part in text.split("|")]
        candidate: dict = {}
        aliases: List[str] = []
        candidate_type: Optional[str] = None

        if len(parts) == 1:
            candidate["name"] = parts[0]
        elif len(parts) == 2:
            candidate["name"] = parts[0]
            aliases = _split_compact_values(parts[1])
        elif len(parts) == 3:
            candidate["identifier"] = parts[0] or None
            candidate["name"] = parts[1] or None
            aliases = _split_compact_values(parts[2])
        else:
            candidate["identifier"] = parts[0] or None
            candidate["name"] = parts[1] or None
            aliases = _split_compact_values(parts[2])
            candidate_type = parts[3] or None

        if aliases:
            candidate["aliases"] = aliases
        if candidate_type:
            candidate["candidate_type"] = candidate_type
        if candidate.get("identifier") or candidate.get("name"):
            parsed.append(candidate)

    return parsed


def _log_retry(retry_state: RetryCallState) -> None:
    """Tenacity hook for logging retry attempts with backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    sleep = retry_state.next_action.sleep if retry_state.next_action else 0
    logger.warning(
        "insert_nodes attempt %d/%d failed: %s -- retrying in %.1fs",
        retry_state.attempt_number,
        INSERT_MAX_RETRIES,
        exc,
        sleep,
    )

def _is_htmx(request: Request) -> bool:
    return request.headers.get("hx-request") == "true"


def _node_to_source(node) -> SourceItem:
    metadata = get_node_metadata(node)
    text = metadata.get("original_text")
    if not text:
        inner = getattr(node, "node", None)
        if inner is not None:
            text = inner.get_content()[:200]
        else:
            text = ""
    return SourceItem(
        filename=metadata.get("filename", "unknown"),
        date=metadata.get("date"),
        score=round(node.score, 4) if node.score is not None else None,
        keywords=metadata.get("keywords"),
        text=text[:200],
        scope=_normalize_scope(metadata.get("scope")),
    )


def _generate_answer_from_nodes(nodes: List, limit: int = 3) -> str:
    """Fallback answer when generation is skipped: stitch top snippets."""
    snippets = []
    for node in nodes[:limit]:
        metadata = get_node_metadata(node)
        text = metadata.get("original_text") or getattr(node, "text", "") or ""
        if text:
            snippets.append(text[:200])
    if not snippets:
        return "Generation skipped; see sources for details."
    return "\n\n".join(snippets)


class IngestOutcome(NamedTuple):
    nodes: List[TextNode]
    skipped: bool
    doc_hash: str
    reused_chunks: Optional[int] = None
    timings: Optional[Dict[str, float]] = None
    empty: bool = False


class IngestCleanupError(RuntimeError):
    """Cleanup of superseded chunks failed after the ingest wrote the store."""

    def __init__(self, message: str, *, partial_write: bool):
        super().__init__(message)
        self.partial_write = partial_write


def _ingest_cleanup_http_exception(exc: IngestCleanupError) -> HTTPException:
    """503 with an explicit partial-write marker: the request must not look ok."""
    return HTTPException(
        status_code=503,
        detail={
            "status": "partial_write" if exc.partial_write else "cleanup_failed",
            "partial_write": exc.partial_write,
            "detail": str(exc),
        },
    )


def _can_reuse_existing_doc(
    existing_doc: Optional[DocPipelineState], doc_hash: str
) -> bool:
    return (
        existing_doc is not None
        and existing_doc.complete
        and existing_doc.doc_hashes == {doc_hash}
        and existing_doc.pipeline_versions == {PIPELINE_VERSION}
    )


def _build_ingest_response(
    *, filename: str, scope: Optional[str], outcome: IngestOutcome
) -> IngestResponse:
    reused = outcome.reused_chunks is not None
    if outcome.skipped:
        status = "skipped"
    elif outcome.empty:
        # Processing produced no chunks: that is not a successful ingest.
        status = "error"
    else:
        status = "ok"
    return IngestResponse(
        status=status,
        chunks=outcome.reused_chunks if reused else len(outcome.nodes),
        filename=filename,
        doc_hash=outcome.doc_hash,
        scope=scope,
        reused=reused,
        error="no chunks produced from document content" if outcome.empty else None,
    )


def _elapsed_ms(started_at: float) -> float:
    return (time.monotonic() - started_at) * 1000.0


def _log_ingest_timings(
    *,
    source: str,
    result: IngestResponse,
    scope: Optional[str],
    outcome: IngestOutcome,
    started_at: float,
) -> None:
    """One structured INFO line per ingest: stage timings, no document text."""
    timings = outcome.timings or {}
    logger.info(
        "Ingest stage timings source=%s file=%s scope=%s status=%s chunks=%d "
        "pipeline_version_reused=%s total_ms=%.1f lookup_ms=%.1f "
        "process_ms=%.1f insert_ms=%.1f",
        source,
        result.filename,
        scope,
        result.status,
        result.chunks,
        result.reused,
        _elapsed_ms(started_at),
        timings.get("lookup_ms", 0.0),
        timings.get("process_ms", 0.0),
        timings.get("insert_ms", 0.0),
    )


async def _prune_superseded_chunks(
    *,
    filename: str,
    scope: Optional[str],
    current_doc_hash: str,
    existing_doc: Optional[DocPipelineState],
    new_chunk_count: int,
    new_version_stored: bool,
) -> None:
    """Remove chunks of versions replaced by the current ingest.

    ``existing_doc`` is the pre-insert snapshot. A changed ``doc_hash`` deletes
    exactly the snapshotted old hashes; an unchanged hash only needs the tail
    ``chunk_index >= new_chunk_count`` removed (a shrunk re-ingest rewrites the
    leading ids in place). A 0-chunk replacement deletes every snapshot hash.
    """
    if existing_doc is None:
        return

    if new_version_stored:
        old_hashes = sorted(
            value
            for value in existing_doc.doc_hashes
            if value and value != current_doc_hash
        )
        kept_indices = (existing_doc.chunks_by_hash or {}).get(
            current_doc_hash
        ) or set()
        tail_floor = (
            new_chunk_count
            if kept_indices and max(kept_indices) >= new_chunk_count
            else None
        )
    else:
        old_hashes = sorted(value for value in existing_doc.doc_hashes if value)
        tail_floor = None

    if not old_hashes and tail_floor is None:
        return

    failures: List[Exception] = []
    if old_hashes:
        try:
            await delete_nodes_by_doc_hashes(filename, old_hashes, scope=scope)
        except Exception as exc:
            failures.append(exc)
    if tail_floor is not None:
        try:
            await delete_nodes_from_chunk_index(
                filename, current_doc_hash, tail_floor, scope=scope
            )
        except Exception as exc:
            failures.append(exc)
    if failures:
        logger.error(
            "Ingest cleanup failed filename=%s scope=%s new_doc_hash=%s "
            "old_doc_hashes=%s tail_floor=%s partial_write=%s errors=%s",
            filename,
            scope,
            current_doc_hash,
            old_hashes,
            tail_floor,
            new_version_stored,
            [str(exc) for exc in failures],
        )
        state = (
            "partial write: new version stored but stale chunks remain"
            if new_version_stored
            else "failed to remove previous document chunks"
        )
        raise IngestCleanupError(
            f"{state} for filename={filename} scope={scope} "
            f"old_doc_hashes={old_hashes} tail_floor={tail_floor}: {failures[0]}",
            partial_write=new_version_stored,
        ) from failures[0]


async def _process_and_insert_content(
    filename: str,
    content: str,
    ingest_date: Optional[str],
    force_update: bool = False,
    scope: Optional[str] = None,
    doc_hash: Optional[str] = None,
) -> IngestOutcome:
    """
    Shared helper to run expensive processing & DB insert without blocking the event loop.
    """
    scope = _normalize_scope(scope)
    content_len = len(content)
    doc_hash = doc_hash or compute_doc_hash(content)
    logger.debug(
        "Begin ingest pipeline file=%s ingest_date=%s content_len=%d doc_hash=%s force_update=%s scope=%s",
        filename,
        ingest_date,
        content_len,
        doc_hash,
        force_update,
        scope,
    )
    
    timings: Dict[str, float] = {}
    lookup_started = time.monotonic()
    existing_doc: Optional[DocPipelineState] = None
    if force_update:
        # Snapshot the current versions BEFORE the insert: the replacement must
        # delete exactly these hashes, never a filename-wide filter that could
        # also hit a version a concurrent worker writes in between.
        existing_doc = await get_doc_pipeline_state(filename, scope=scope)
        if _can_reuse_existing_doc(existing_doc, doc_hash):
            logger.info(
                "Reusing existing document file=%s doc_hash=%s scope=%s chunks=%d pipeline_version=%d (force_update no-op)",
                filename,
                doc_hash,
                scope,
                len(existing_doc.chunk_indices),
                PIPELINE_VERSION,
            )
            timings["lookup_ms"] = _elapsed_ms(lookup_started)
            return IngestOutcome(
                [],
                False,
                doc_hash,
                reused_chunks=len(existing_doc.chunk_indices),
                timings=timings,
            )
    elif await adoc_exists(doc_hash, scope=scope):
        logger.info(
            "Skipping ingest for file=%s doc_hash=%s scope=%s (already exists)",
            filename,
            doc_hash,
            scope,
        )
        timings["lookup_ms"] = _elapsed_ms(lookup_started)
        return IngestOutcome([], True, doc_hash, timings=timings)
    timings["lookup_ms"] = _elapsed_ms(lookup_started)

    start = time.monotonic()
    nodes = await process_file(
        filename, content, ingest_date=ingest_date, doc_hash=doc_hash, scope=scope
    )
    processing_elapsed = time.monotonic() - start
    timings["process_ms"] = processing_elapsed * 1000.0
    logger.debug(
        "process_file finished file=%s nodes=%d duration=%.2fs",
        filename,
        len(nodes),
        processing_elapsed,
    )
    if nodes:
        insert_start = time.monotonic()
        await _insert_nodes_with_retry(nodes)
        insert_elapsed = time.monotonic() - insert_start
        timings["insert_ms"] = insert_elapsed * 1000.0
        logger.debug(
            "Inserted nodes file=%s count=%d duration=%.2fs",
            filename,
            len(nodes),
            insert_elapsed,
        )
        if force_update:
            logger.info(
                "Force update enabled: pruning superseded chunks for filename=%s scope=%s current_doc_hash=%s",
                filename,
                scope,
                doc_hash,
            )
            _clear_query_cache(f"force_update replace filename={filename} scope={scope}")
            await _prune_superseded_chunks(
                filename=filename,
                scope=scope,
                current_doc_hash=doc_hash,
                existing_doc=existing_doc,
                new_chunk_count=len(nodes),
                new_version_stored=True,
            )
    else:
        logger.warning(
            "Skipping insert for file=%s because no nodes were produced",
            filename,
        )
        if force_update:
            # An empty re-ingest replaces the document with nothing: the old
            # chunks must go, otherwise the store keeps a document the ingest
            # just claimed to replace.
            logger.warning(
                "Empty force_update output: removing previous chunks for filename=%s scope=%s",
                filename,
                scope,
            )
            _clear_query_cache(f"force_update empty filename={filename} scope={scope}")
            await _prune_superseded_chunks(
                filename=filename,
                scope=scope,
                current_doc_hash=doc_hash,
                existing_doc=existing_doc,
                new_chunk_count=0,
                new_version_stored=False,
            )
    total_elapsed = time.monotonic() - start
    logger.debug(
        "Ingest pipeline finished file=%s total_duration=%.2fs",
        filename,
        total_elapsed,
    )
    return IngestOutcome(nodes, False, doc_hash, timings=timings, empty=not nodes)


async def _process_and_insert_content_deduped(
    filename: str,
    content: str,
    ingest_date: Optional[str],
    *,
    force_update: bool = False,
    scope: Optional[str] = None,
) -> IngestOutcome:
    scope = _normalize_scope(scope)
    # One normalization for every ingest entry point, so the same document
    # uploaded as a file or posted as text hashes identically.
    content = content.strip()
    doc_hash = compute_doc_hash(content)
    doc_key = _ingest_doc_key(filename, scope)
    request_key = _ingest_request_key(
        filename,
        scope=scope,
        doc_hash=doc_hash,
        ingest_date=ingest_date,
        force_update=force_update,
    )

    existing = _INGEST_REQUEST_FUTURES.get(request_key)
    if existing is not None:
        logger.info(
            "Joining in-flight ingest request file=%s scope=%s force_update=%s doc_hash=%s",
            filename,
            scope,
            force_update,
            doc_hash,
        )
        return await asyncio.shield(existing)

    async with _ingest_doc_lock(doc_key):
        existing = _INGEST_REQUEST_FUTURES.get(request_key)
        if existing is not None:
            logger.info(
                "Joining in-flight ingest request after lock file=%s scope=%s force_update=%s doc_hash=%s",
                filename,
                scope,
                force_update,
                doc_hash,
            )
            return await asyncio.shield(existing)

        future: asyncio.Future = asyncio.get_running_loop().create_future()
        future.add_done_callback(
            lambda fut: None if fut.cancelled() else fut.exception()
        )
        _INGEST_REQUEST_FUTURES[request_key] = future
        try:
            result = await _process_and_insert_content(
                filename,
                content,
                ingest_date,
                force_update=force_update,
                scope=scope,
                doc_hash=doc_hash,
            )
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        else:
            if not future.done():
                future.set_result(result)
            return result
        finally:
            current = _INGEST_REQUEST_FUTURES.get(request_key)
            if current is future:
                _INGEST_REQUEST_FUTURES.pop(request_key, None)



async def _insert_nodes_with_retry(nodes: List[TextNode]) -> None:
    if not nodes:
        return
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(INSERT_MAX_RETRIES),
        wait=wait_exponential_jitter(
            initial=INSERT_RETRY_BACKOFF,
            max=INSERT_RETRY_BACKOFF * 4,
            jitter=INSERT_RETRY_BACKOFF,
        ),
        reraise=True,
        before_sleep=_log_retry,
    ):
        with attempt:
            await insert_nodes(nodes)
            logger.info(
                "insert_nodes succeeded attempt=%d node_count=%d",
                attempt.retry_state.attempt_number,
                len(nodes),
            )


async def _ingest_single_upload(upload: UploadFile, force_update: bool = False, scope: Optional[str] = None) -> IngestResponse:
    started_at = time.monotonic()
    logger.info("Batch ingest processing file=%s force_update=%s scope=%s", upload.filename, force_update, scope)
    try:
        raw_bytes = await upload.read()
        logger.debug(
            "Read batch upload file=%s bytes=%d",
            upload.filename,
            len(raw_bytes or b""),
        )
        content = _decode_upload_bytes(raw_bytes, upload.filename)
        ingest_date = _extract_upload_date(upload)
        outcome = await _process_and_insert_content_deduped(
            upload.filename, content, ingest_date, force_update=force_update, scope=scope
        )
        result = _build_ingest_response(
            filename=upload.filename, scope=scope, outcome=outcome
        )
        _log_ingest_timings(
            source="batch",
            result=result,
            scope=scope,
            outcome=outcome,
            started_at=started_at,
        )
        return result
    finally:
        try:
            await upload.close()
        except Exception:
            pass


@app.post("/ingest", response_model=IngestResponse)
async def ingest_api(
    file: UploadFile = File(...), 
    force_update: bool = Form(False),
    scope: Optional[str] = Form(None)
) -> IngestResponse:
    scope = _normalize_scope(scope)
    if not (file.filename.endswith(".md") or file.filename.endswith(".txt")):
        raise HTTPException(status_code=400, detail="Only .md or .txt supported")

    logger.info("Ingest single file=%s force_update=%s scope=%s", file.filename, force_update, scope)
    started_at = time.monotonic()
    raw_bytes = await file.read()
    byte_len = len(raw_bytes or b"")
    logger.debug("Received upload file=%s size_bytes=%d", file.filename, byte_len)
    content = _decode_upload_bytes(raw_bytes, file.filename)
    ingest_date = _extract_upload_date(file)
    try:
        outcome = await _process_and_insert_content_deduped(
            file.filename, content, ingest_date, force_update=force_update, scope=scope
        )
    except IngestCleanupError as exc:
        raise _ingest_cleanup_http_exception(exc) from exc
    except DocumentAnalysisError as exc:
        status_code = 503 if getattr(exc, "retryable", True) else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except Exception as exc:
        _raise_if_transient_infra(exc)
        raise
    result = _build_ingest_response(
        filename=file.filename, scope=scope, outcome=outcome
    )
    _log_ingest_timings(
        source="file",
        result=result,
        scope=scope,
        outcome=outcome,
        started_at=started_at,
    )
    if result.status == "ok":
        _clear_query_cache(f"ingest file={file.filename}")
    return result


@app.post("/ingest/batch", response_model=List[IngestResponse])
async def ingest_batch(
    files: List[UploadFile] = File(...),
    force_update: bool = Form(False),
    scope: Optional[str] = Form(None)
) -> List[IngestResponse]:
    scope = _normalize_scope(scope)
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files in one batch ({len(files)}); max allowed is {MAX_BATCH_FILES}. Please split the upload.",
        )

    for upload in files:
        if not (upload.filename.endswith(".md") or upload.filename.endswith(".txt")):
            raise HTTPException(
                status_code=400,
                detail=f"Only .md or .txt supported: {upload.filename}",
            )

    logger.info(
        "Batch ingest start files=%d concurrency=%d force_update=%s scope=%s",
        len(files),
        BATCH_INGEST_CONCURRENCY,
        force_update,
        scope
    )
    concurrency = BATCH_INGEST_CONCURRENCY
    responses: List[Optional[IngestResponse]] = [None] * len(files)
    in_flight: set[asyncio.Task] = set()

    async def _runner(idx: int, upload: UploadFile) -> tuple[int, IngestResponse]:
        try:
            result = await _ingest_single_upload(upload, force_update=force_update, scope=scope)
            return idx, result
        except Exception as exc:  # pragma: no cover - defensive logging
            detail = getattr(exc, "detail", str(exc))
            logger.error("Batch ingest failed file=%s error=%s", upload.filename, detail)
            return idx, IngestResponse(
                status="error",
                chunks=0,
                filename=upload.filename,
                error=str(detail),
            )

    # Prime initial workers up to the concurrency limit
    next_index = 0
    while next_index < len(files) and len(in_flight) < concurrency:
        task = asyncio.create_task(_runner(next_index, files[next_index]))
        in_flight.add(task)
        next_index += 1

    while in_flight:
        done, in_flight = await asyncio.wait(
            in_flight, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            idx, result = await task
            responses[idx] = result
            if next_index < len(files):
                task = asyncio.create_task(_runner(next_index, files[next_index]))
                in_flight.add(task)
                next_index += 1

    # Fill any missing (should not happen) with error placeholders
    for i, value in enumerate(responses):
        if value is None:
            responses[i] = IngestResponse(
                status="error",
                chunks=0,
                filename=files[i].filename if i < len(files) else f"unknown_{i}",
                error="unknown failure",
            )

    success_count = sum(
        1 for item in responses if item and item.status and item.status.lower() == "ok"
    )
    if success_count > 0:
        _clear_query_cache(f"ingest_batch success_count={success_count}")
    logger.info(
        "Batch ingest finished total_files=%d succeeded=%d failed=%d",
        len(responses),
        success_count,
        len(responses) - success_count,
    )
    return [resp for resp in responses if resp is not None]


@app.post("/ingest/text", response_model=IngestResponse)
async def ingest_text_api(request: Request, body: TextIngestRequest) -> IngestResponse:
    content = body.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="content must not be empty")

    # 尝试从 X-File-Mtime header 提取日期
    header_value = request.headers.get("x-file-mtime")
    ingest_date = None
    if header_value:
        ingest_date = _parse_epoch_date(header_value) or _parse_iso_date(header_value)
        if not ingest_date:
            logger.warning(
                "Failed to parse X-File-Mtime header=%r for text ingest",
                header_value,
            )
        else:
            logger.debug(
                "Resolved ingest date %s from X-File-Mtime header for text ingest",
                ingest_date,
            )
    
    # 如果 header 中没有日期或解析失败，使用当前时间
    now = now_in_app_tz()
    if not ingest_date:
        ingest_date = now.strftime("%Y-%m-%d")

    filename = body.filename or f"inline_{now.strftime('%Y%m%d_%H%M%S')}.md"
    scope = _normalize_scope(body.scope)
    logger.info("Text ingest filename=%s date=%s force_update=%s scope=%s", filename, ingest_date, body.force_update, scope)
    logger.debug(
        "Text ingest filename=%s raw_len=%d stripped_len=%d",
        filename,
        len(body.content),
        len(content),
    )
    started_at = time.monotonic()
    try:
        outcome = await _process_and_insert_content_deduped(
            filename, content, ingest_date, force_update=body.force_update, scope=scope
        )
    except IngestCleanupError as exc:
        raise _ingest_cleanup_http_exception(exc) from exc
    except DocumentAnalysisError as exc:
        status_code = 503 if getattr(exc, "retryable", True) else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except Exception as exc:
        _raise_if_transient_infra(exc)
        raise
    result = _build_ingest_response(
        filename=filename, scope=scope, outcome=outcome
    )
    _log_ingest_timings(
        source="text",
        result=result,
        scope=scope,
        outcome=outcome,
        started_at=started_at,
    )
    if result.status == "ok":
        _clear_query_cache(f"ingest_text filename={filename}")
    return result


@app.post("/chat", response_model=ChatResponse)
async def chat_api(req: ChatRequest) -> ChatResponse:
    started_at = time.perf_counter()
    logger.info(
        "Chat request query=%r start=%s end=%s filename=%s contains=%s any=%s all=%s scope=%s",
        req.query,
        req.start_date,
        req.end_date,
        req.filename,
        req.filename_contains,
        req.keywords_any,
        req.keywords_all,
        req.scope,
    )
    key = _cache_key(req)
    if key in CACHE:
        cached = CACHE[key]
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        logger.info("Cache hit for query hash=%s elapsed_ms=%d", key, elapsed_ms)
        return ChatResponse(**cached)

    engine = get_query_engine(
        start_date=req.start_date,
        end_date=req.end_date,
        filename=req.filename,
        filename_contains=req.filename_contains,
        skip_rerank=req.skip_rerank,
        keywords_any=req.keywords_any,
        keywords_all=req.keywords_all,
        scope=req.scope,
    )

    if req.skip_generation:
        retriever = getattr(engine, "_retriever", None)
        if retriever is None:
            raise HTTPException(status_code=500, detail="Retriever unavailable")
        query_bundle = QueryBundle(req.query)
        try:
            async for attempt in AsyncRetrying(
                reraise=True,
                retry=retry_if_exception(_is_transient_query_error),
                stop=stop_after_attempt(QUERY_MAX_RETRIES),
                wait=wait_exponential_jitter(
                    initial=QUERY_RETRY_BACKOFF,
                    max=QUERY_RETRY_BACKOFF * 8,
                    jitter=QUERY_RETRY_BACKOFF,
                ),
                before_sleep=_log_query_retry,
            ):
                with attempt:
                    source_nodes = await retriever.aretrieve(query_bundle)
        except Exception as exc:
            # Infra-class failures (qdrant/embedding transport) map to 503 first,
            # matching the generation branch's order; other upstream errors follow
            # the same contract as generation failures: 503 (+Retry-After when
            # known) for transient trouble, 502 for permanent config faults -
            # never a bare 500.
            _raise_if_transient_infra(exc)
            logger.warning("Upstream error during skip_generation retrieval: %s", exc)
            raise _llm_upstream_http_exception(exc) from exc
        postprocessors = getattr(engine, "_node_postprocessors", []) or []
        for processor in postprocessors:
            try:
                source_nodes = await processor.apostprocess_nodes(source_nodes, query_bundle)
            except Exception as exc:
                logger.warning("Postprocessor failed, skipping: %s", exc)
        response_answer = _generate_answer_from_nodes(source_nodes)
    else:
        try:
            async for attempt in AsyncRetrying(
                reraise=True,
                retry=retry_if_exception(_is_transient_query_error),
                stop=stop_after_attempt(QUERY_MAX_RETRIES),
                wait=wait_exponential_jitter(
                    initial=QUERY_RETRY_BACKOFF,
                    max=QUERY_RETRY_BACKOFF * 8,
                    jitter=QUERY_RETRY_BACKOFF,
                ),
                before_sleep=_log_query_retry,
            ):
                with attempt:
                    response = await engine.aquery(req.query)
        except LLMPoolExhaustedError as exc:
            logger.warning("LLM pool exhausted during chat generation: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="LLM model pool temporarily exhausted; please retry",
            ) from exc
        except Exception as exc:
            # Map every upstream LLM failure class consistently (429/5xx/timeout
            # -> 503 with Retry-After passthrough; permanent config -> 502).
            _raise_if_transient_infra(exc)
            logger.warning("LLM upstream error during chat generation: %s", exc)
            raise _llm_upstream_http_exception(exc) from exc
        source_nodes = getattr(response, "source_nodes", []) or []
        response_answer = str(response)

    final_k = int(os.getenv("FINAL_TOP_K", "10"))
    result_nodes = source_nodes[:final_k]

    rerank_degraded = get_engine_rerank_degraded(engine)
    result_payload: Dict = {
        "answer": response_answer,
        "sources": [_node_to_source(node).model_dump() for node in result_nodes],
        "rerank_degraded": rerank_degraded,
    }
    if rerank_degraded:
        # A degraded result (rerank fell back to retrieval order) must not be
        # cached: the entry would pin the degraded ranking until the TTL
        # expires even after the rerank service recovers.
        logger.info("Skipping query cache write for degraded result hash=%s", key)
    else:
        CACHE[key] = result_payload
    top_filenames = [item["filename"] for item in result_payload["sources"]]
    logger.info(
        "Chat response final_nodes=%d returned=%d top_files=%s answer_len=%d elapsed_ms=%d",
        len(source_nodes),
        len(result_nodes),
        top_filenames,
        len(result_payload["answer"]),
        int((time.perf_counter() - started_at) * 1000),
    )
    return ChatResponse(**result_payload)


_GROUNDING_TIER_ORDER = (
    "body_grounded",
    "relation_grounded",
    "list_only",
    "not_found",
)


def _log_grounding_request(
    request: GroundingRequest,
    response: GroundingResponse,
    started_at: float,
) -> None:
    """One structured INFO line per grounding request; never echoes candidate text."""
    tier_counts = {tier: 0 for tier in _GROUNDING_TIER_ORDER}
    for item in response.candidate_results:
        tier_counts[item.relevance_tier] = tier_counts.get(item.relevance_tier, 0) + 1
    selector = request.document
    logger.info(
        "Grounding request filename=%s doc_hash=%s scope=%s candidates=%d total_ms=%.1f "
        "body_grounded=%d relation_grounded=%d list_only=%d not_found=%d",
        selector.filename or "-",
        selector.doc_hash or "-",
        request.scope or selector.scope,
        len(request.candidates),
        _elapsed_ms(started_at),
        tier_counts["body_grounded"],
        tier_counts["relation_grounded"],
        tier_counts["list_only"],
        tier_counts["not_found"],
    )


@app.post("/grounding/query", response_model=GroundingResponse)
async def grounding_api(req: GroundingRequest) -> GroundingResponse:
    started_at = time.monotonic()
    try:
        response = await run_grounding_query(req)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _raise_if_transient_infra(exc)
        raise
    _log_grounding_request(req, response, started_at)
    return response


@app.post("/chat/lod", response_model=ChatResponse)
async def chat_lod_api(req: ChatRequest) -> ChatResponse:
    """
    Two-stage hierarchical retrieval endpoint.
    L1: Retrieve broad candidates & identify top documents.
    L2: Focus generation on those top documents.
    """
    started_at = time.perf_counter()
    logger.info("LOD Chat request query=%r scope=%s", req.query, req.scope)
    
    # We don't cache LOD requests yet, or we can reuse CACHE but with a different key prefix?
    # For now, no cache for simplicity of the new feature.
    
    try:
        result = await perform_hierarchical_search(
            query=req.query,
            scope=req.scope,
            start_date=req.start_date,
            end_date=req.end_date,
            filename=req.filename,
            filename_contains=req.filename_contains,
            keywords_any=req.keywords_any,
            keywords_all=req.keywords_all,
            skip_rerank=req.skip_rerank,
            skip_generation=req.skip_generation,
        )
    except LLMPoolExhaustedError as exc:
        logger.warning("LLM pool exhausted during LOD search: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="LLM model pool temporarily exhausted; please retry",
        ) from exc
    except Exception as exc:
        _raise_if_transient_infra(exc)
        logger.warning("LLM upstream error during LOD search: %s", exc)
        raise _llm_upstream_http_exception(exc) from exc
        
    if result is None:
        logger.info(
            "LOD Chat response final_nodes=0 returned=0 answer_len=%d elapsed_ms=%d",
            len("No relevant documents found in L1 search."),
            int((time.perf_counter() - started_at) * 1000),
        )
        return ChatResponse(answer="No relevant documents found in L1 search.", sources=[])

    if result.nodes is not None:
        # Retrieval-only mode (skip_generation): same stitched-snippet fallback
        # answer as /chat.
        source_nodes = result.nodes
        response_answer = _generate_answer_from_nodes(source_nodes)
    else:
        source_nodes = getattr(result.response, "source_nodes", []) or []
        response_answer = str(result.response)

    final_k = int(os.getenv("FINAL_TOP_K", "10"))
    result_nodes = source_nodes[:final_k]

    result_payload: Dict = {
        "answer": response_answer,
        "sources": [_node_to_source(node).model_dump() for node in result_nodes],
        "rerank_degraded": result.rerank_degraded,
    }
    logger.info(
        "LOD Chat response final_nodes=%d returned=%d answer_len=%d elapsed_ms=%d",
        len(source_nodes),
        len(result_nodes),
        len(result_payload["answer"]),
        int((time.perf_counter() - started_at) * 1000),
    )
    return ChatResponse(**result_payload)


@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents_api(
    search: Optional[str] = Query(None),
    limit: int = Query(1000, ge=1, le=1000),
) -> List[DocumentInfo]:
    """API to list all documents."""
    normalized_search = (search or "").strip() or None
    docs = await list_all_documents(limit=limit, search=normalized_search)
    return [DocumentInfo(**d) for d in docs]


@app.delete("/documents/{filename}")
async def delete_document_api(filename: str, scope: Optional[str] = Query(None)):
    """API to delete a document by filename."""
    scope = _normalize_scope(scope)
    try:
        success = await delete_nodes_by_filename(filename, scope=scope)
    except Exception as exc:
        logger.exception("Delete document failed filename=%s scope=%s", filename, scope)
        raise HTTPException(
            status_code=503,
            detail=f"Failed to delete document due to storage error: {exc}",
        ) from exc
    if not success:
        target = f"{filename} (scope={scope})" if scope else f"{filename} (unscoped)"
        raise HTTPException(status_code=404, detail=f"Document not found: {target}")
    # Clear cache since the data has changed
    CACHE.clear()
    return {"status": "ok", "filename": filename, "scope": scope}


@app.get("/ui/documents", response_class=HTMLResponse)
async def list_documents_ui(
    request: Request,
    search: Optional[str] = Query(None),
    limit: Optional[int] = Query(DOCUMENT_UI_DEFAULT_LIMIT),
) -> HTMLResponse:
    """UI fragment for listing documents (HTMX)."""
    normalized_search = (search or "").strip() or None
    normalized_limit = _clamp_document_limit(limit)
    docs = await list_all_documents(limit=normalized_limit, search=normalized_search)
    return templates.TemplateResponse(
        request,
        "partials/document_list.html",
        {
            "documents": docs,
            "document_search": normalized_search or "",
            "document_limit": normalized_limit,
        },
    )


@app.delete("/ui/documents/{filename}", response_class=HTMLResponse)
async def delete_document_ui(
    request: Request,
    filename: str,
    scope: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: Optional[int] = Query(DOCUMENT_UI_DEFAULT_LIMIT),
) -> HTMLResponse:
    """HTMX endpoint to delete a document and return the updated list."""
    scope = _normalize_scope(scope)
    normalized_search = (search or "").strip() or None
    normalized_limit = _clamp_document_limit(limit)
    try:
        success = await delete_nodes_by_filename(filename, scope=scope)
    except Exception as exc:
        logger.exception("Delete document failed filename=%s scope=%s", filename, scope)
        error_html = (
            '<div class="alert alert-error shadow-lg"><div>'
            '<span class="text-lg font-semibold">删除失败</span>'
            f'<p class="text-sm">{exc}</p>'
            "</div></div>"
        )
        return HTMLResponse(error_html)
    if not success:
        target = f"{filename} (scope={scope})" if scope else f"{filename} (unscoped)"
        raise HTTPException(status_code=404, detail=f"Document not found: {target}")
    CACHE.clear()
    # After deletion, return the updated list fragment
    docs = await list_all_documents(limit=normalized_limit, search=normalized_search)
    return templates.TemplateResponse(
        request,
        "partials/document_list.html",
        {
            "documents": docs,
            "document_search": normalized_search or "",
            "document_limit": normalized_limit,
        },
    )


@app.get("/", response_class=HTMLResponse)
async def dashboard_page(request: Request) -> HTMLResponse:
    metrics = await get_collection_metrics()
    cache_stats = {
        "entries": len(CACHE),
        "maxsize": CACHE.maxsize,
        "ttl": getattr(CACHE, "ttl", 0),
    }
    llm_summary = get_llm_model_summary()
    config_snapshot = {
        "llm_model": (
            f"chat={','.join(llm_summary['chat'])}; "
            f"ingest={','.join(llm_summary['ingest'])}"
        ),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "unknown"),
        "rerank_model": os.getenv("RERANK_MODEL", "unknown"),
        "collection_name": metrics.get("collection_name"),
        "top_k": int(os.getenv("TOP_K_RETRIEVAL", "100")),
        "top_n_rerank": int(os.getenv("TOP_N_RERANK", "20")),
        "final_top_k": int(os.getenv("FINAL_TOP_K", "10")),
        "batch_concurrency": BATCH_INGEST_CONCURRENCY,
        "max_batch_files": MAX_BATCH_FILES,
    }
    context = {
        "metrics": metrics,
        "cache_stats": cache_stats,
        "config": config_snapshot,
    }
    return templates.TemplateResponse(request, "dashboard.html", context)


@app.get("/ui/upload", response_class=HTMLResponse)
async def upload_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "upload_single.html")


@app.get("/ui/upload/batch", response_class=HTMLResponse)
async def upload_batch_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "upload_batch.html")


@app.get("/ui/chat", response_class=HTMLResponse)
async def chat_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "chat.html")


@app.get("/ui/grounding", response_class=HTMLResponse)
async def grounding_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "grounding.html",
        {
            "form_data": {
                "doc_hash": "",
                "filename": "",
                "scope": "",
                "candidates_text": "",
                "max_excerpts": 3,
                "skip_rerank": False,
            }
        },
    )


@app.get("/ui/documents/manage", response_class=HTMLResponse)
async def documents_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "documents.html",
        {
            "document_search": "",
            "document_limit": DOCUMENT_UI_DEFAULT_LIMIT,
        },
    )


@app.post("/ui/ingest", response_class=HTMLResponse)
async def upload_via_ui(
    request: Request, 
    file: UploadFile = File(...),
    force_update: Optional[str] = Form(None),
    scope: Optional[str] = Form(None),
) -> HTMLResponse:
    is_htmx = _is_htmx(request)
    template_name = "partials/upload_result.html" if is_htmx else "upload_single.html"
    context = {}
    try:
        force_val = _parse_bool(force_update)
        result = await ingest_api(file, force_update=force_val, scope=_normalize_scope(scope))
        context["result"] = result.model_dump()
    except HTTPException as exc:
        context["error"] = exc.detail
    except Exception as exc:
        context["error"] = str(exc)
    return templates.TemplateResponse(request, template_name, context)


@app.post("/ui/ingest/batch", response_class=HTMLResponse)
async def upload_batch_via_ui(
    request: Request, 
    files: List[UploadFile] = File(...),
    force_update: Optional[str] = Form(None),
    scope: Optional[str] = Form(None),
) -> HTMLResponse:
    is_htmx = _is_htmx(request)
    template_name = "partials/batch_result.html" if is_htmx else "upload_batch.html"
    context = {}
    try:
        force_val = _parse_bool(force_update)
        results = await ingest_batch(files, force_update=force_val, scope=_normalize_scope(scope))
        context["results"] = [item.model_dump() for item in results]
    except HTTPException as exc:
        context["error"] = exc.detail
    except Exception as exc:
        context["error"] = str(exc)
    return templates.TemplateResponse(request, template_name, context)


@app.post("/ui/chat/query", response_class=HTMLResponse)
async def chat_via_ui(
    request: Request,
    query: str = Form(...),
    query_mode: Optional[str] = Form("chat"),
    start_date: Optional[str] = Form(None),
    end_date: Optional[str] = Form(None),
    filename: Optional[str] = Form(None),
    filename_contains: Optional[str] = Form(None),
    keywords_any: Optional[str] = Form(None),
    keywords_all: Optional[str] = Form(None),
    skip_rerank: Optional[str] = Form(None),
    skip_generation: Optional[str] = Form(None),
    scope: Optional[str] = Form(None),
) -> HTMLResponse:
    query_mode = (query_mode or "chat").strip().lower()
    req_body = ChatRequest(
        query=query,
        start_date=start_date or None,
        end_date=end_date or None,
        filename=filename or None,
        filename_contains=filename_contains or None,
        keywords_any=_parse_keywords(keywords_any),
        keywords_all=_parse_keywords(keywords_all),
        skip_rerank=_parse_bool(skip_rerank),
        skip_generation=_parse_bool(skip_generation),
        scope=_normalize_scope(scope),
    )
    is_htmx = _is_htmx(request)
    template_name = "partials/chat_result.html" if is_htmx else "chat.html"
    context = {"query_mode": query_mode}
    try:
        if query_mode == "lod":
            result = await chat_lod_api(req_body)
        else:
            result = await chat_api(req_body)
        context["result"] = result.model_dump()
    except HTTPException as exc:
        context["error"] = exc.detail
    except Exception as exc:
        context["error"] = str(exc)
    return templates.TemplateResponse(request, template_name, context)


@app.post("/ui/grounding/query", response_class=HTMLResponse)
async def grounding_via_ui(
    request: Request,
    doc_hash: Optional[str] = Form(None),
    filename: Optional[str] = Form(None),
    scope: Optional[str] = Form(None),
    candidates_text: Optional[str] = Form(None),
    max_excerpts: int = Form(3),
    skip_rerank: Optional[str] = Form(None),
) -> HTMLResponse:
    is_htmx = _is_htmx(request)
    template_name = "partials/grounding_result.html" if is_htmx else "grounding.html"
    normalized_scope = _normalize_scope(scope)
    context = {
        "form_data": {
            "doc_hash": (doc_hash or "").strip(),
            "filename": (filename or "").strip(),
            "scope": normalized_scope or "",
            "candidates_text": candidates_text or "",
            "max_excerpts": max_excerpts,
            "skip_rerank": _parse_bool(skip_rerank),
        }
    }
    try:
        request_body = GroundingRequest.model_validate(
            {
                "document": {
                    "doc_hash": (doc_hash or "").strip() or None,
                    "filename": (filename or "").strip() or None,
                    "scope": normalized_scope,
                },
                "scope": normalized_scope,
                "candidates": _parse_grounding_candidates(candidates_text),
                "max_excerpts": max_excerpts,
                "skip_rerank": _parse_bool(skip_rerank),
            }
        )
        result = await grounding_api(request_body)
        context["result"] = result.model_dump()
    except HTTPException as exc:
        context["error"] = exc.detail
    except Exception as exc:
        context["error"] = str(exc)
    return templates.TemplateResponse(request, template_name, context)

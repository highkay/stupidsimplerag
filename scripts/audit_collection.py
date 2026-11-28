#!/usr/bin/env python3
"""Read-only integrity audit for the Qdrant v2 collection.

Scrolls points with only the ``filename`` and ``scope`` payload fields,
aggregates chunk counts per ``(filename, scope)``, and reconciles the
result against an RQ registry export supplied with ``--source``.

Exit codes:
    0  report written
    1  runtime failure (Qdrant or filesystem)
    2  malformed input (bad --source/--samples/--max-points/config)

The script never writes to Qdrant: it only calls ``POST /points/scroll``.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCROLL_LIMIT = 256
REQUEST_TIMEOUT_S = 30.0
DEFAULT_MAX_POINTS = 3_000_000
DOTENV_PATH = Path(".env")

DocKey = Tuple[str, Optional[str]]


class AuditInputError(Exception):
    """Malformed user input; reported with exit code 2."""


class AuditRuntimeError(Exception):
    """Qdrant or filesystem failure; reported with exit code 1."""


def load_dotenv(path: Path = DOTENV_PATH) -> None:
    """Load a dotenv-compatible KEY=VALUE file without overriding os.environ.

    Supports comments, an ``export`` prefix, quoted values and inline ``#``
    comments on unquoted values. A missing file is not an error.
    """
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            comment_at = value.find(" #")
            if comment_at != -1:
                value = value[:comment_at].rstrip()
        os.environ.setdefault(key, value)


def _clean_filename(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AuditInputError(f"{where}: filename must be a non-empty string")
    return value.strip()


def _clean_scope(value: Any, where: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise AuditInputError(f"{where}: scope must be a string or null")
    cleaned = value.strip()
    return cleaned or None


def _read_source_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise AuditInputError(f"cannot read --source file {path}: {exc}") from exc


def _parse_source_json(path: Path) -> List[DocKey]:
    text = _read_source_text(path)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AuditInputError(
            f"--source file {path} is not valid JSON: {exc.msg} (line {exc.lineno})"
        ) from exc
    if not isinstance(data, list):
        raise AuditInputError(
            f"--source file {path} must contain a JSON array of "
            '{"filename", "scope"} objects'
        )
    keys: List[DocKey] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise AuditInputError(
                f"--source item {index} must be an object, got {type(item).__name__}"
            )
        where = f"--source item {index}"
        keys.append(
            (
                _clean_filename(item.get("filename"), where),
                _clean_scope(item.get("scope"), where),
            )
        )
    return keys


def _parse_source_csv(path: Path) -> List[DocKey]:
    text = _read_source_text(path)
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise AuditInputError(f"--source CSV {path} is empty")

    header = [cell.strip().lower() for cell in rows[0]]
    if "filename" in header:
        filename_index = header.index("filename")
        scope_index = header.index("scope") if "scope" in header else None
        data_rows = rows[1:]
        first_line = 2
    else:
        filename_index, scope_index = 0, 1
        data_rows = rows
        first_line = 1

    keys: List[DocKey] = []
    for line_number, row in enumerate(data_rows, start=first_line):
        if not row or all(not cell.strip() for cell in row):
            continue
        if filename_index >= len(row):
            raise AuditInputError(
                f"--source CSV {path} line {line_number}: missing filename column"
            )
        where = f"--source CSV line {line_number}"
        filename = _clean_filename(row[filename_index], where)
        scope = None
        if scope_index is not None and scope_index < len(row):
            scope = _clean_scope(row[scope_index], where)
        keys.append((filename, scope))
    return keys


def parse_source_file(path: Path) -> List[DocKey]:
    """Parse an RQ registry export: JSON array or CSV with filename[,scope]."""
    if not path.is_file():
        raise AuditInputError(f"--source file not found: {path}")
    if path.suffix.lower() == ".csv":
        keys = _parse_source_csv(path)
    else:
        keys = _parse_source_json(path)
    if not keys:
        raise AuditInputError(f"--source file {path} contains no documents")
    return list(dict.fromkeys(keys))


def parse_samples(value: str) -> List[str]:
    """Parse ``--samples``: comma-separated filenames or ``@file.json``."""
    text = value.strip()
    if not text:
        raise AuditInputError("--samples is empty")
    if text.startswith("@"):
        path = Path(text[1:])
        if not path.is_file():
            raise AuditInputError(f"--samples JSON file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except OSError as exc:
            raise AuditInputError(f"cannot read --samples file {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise AuditInputError(
                f"--samples file {path} is not valid JSON: {exc.msg} (line {exc.lineno})"
            ) from exc
        if not isinstance(data, list):
            raise AuditInputError(
                f"--samples file {path} must contain a JSON array of filenames"
            )
        names = [
            _clean_filename(item, f"--samples item {index}")
            for index, item in enumerate(data)
        ]
    else:
        names = [
            _clean_filename(part, "--samples")
            for part in text.split(",")
            if part.strip()
        ]
    if not names:
        raise AuditInputError("--samples resolved to an empty list")
    return list(dict.fromkeys(names))


def _base_url(host: str, port: int) -> str:
    host = host.strip()
    if host.startswith(("http://", "https://")):
        return host.rstrip("/")
    https = os.environ.get("QDRANT_HTTPS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    scheme = "https" if https else "http"
    return f"{scheme}://{host}:{port}"


def _env_int(name: str, fallback: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return fallback
    try:
        return int(raw)
    except ValueError:
        raise AuditInputError(f"{name} must be an integer, got {raw!r}") from None


def http_post_json(
    base_url: str,
    path: str,
    payload: Dict[str, Any],
    timeout: float = REQUEST_TIMEOUT_S,
) -> Dict[str, Any]:
    """POST a JSON body and return the parsed JSON response."""
    url = base_url.rstrip("/") + path
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    api_key = os.environ.get("QDRANT_API_KEY", "").strip()
    if api_key:
        request.add_header("api-key", api_key)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()[:500]
        raise AuditRuntimeError(
            f"Qdrant HTTP {exc.code} for {path}: {detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AuditRuntimeError(f"Qdrant request failed for {path}: {exc}") from exc
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditRuntimeError(
            f"Qdrant returned invalid JSON for {path}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AuditRuntimeError(
            f"Qdrant returned an unexpected response for {path}: "
            f"{type(parsed).__name__}"
        )
    return parsed


def scroll_page(
    base_url: str,
    collection: str,
    *,
    limit: int,
    offset: Any = None,
    flt: Optional[Dict[str, Any]] = None,
    timeout: float = REQUEST_TIMEOUT_S,
) -> Tuple[List[Any], Any]:
    """Fetch one page of points with only the filename/scope payload fields."""
    if not 1 <= limit <= SCROLL_LIMIT:
        raise AuditRuntimeError(f"scroll limit out of range: {limit}")
    body: Dict[str, Any] = {
        "limit": limit,
        "with_payload": ["filename", "scope"],
        "with_vector": False,
    }
    if offset is not None:
        body["offset"] = offset
    if flt is not None:
        body["filter"] = flt
    path = f"/collections/{urllib.parse.quote(collection, safe='')}/points/scroll"
    data = http_post_json(base_url, path, body, timeout=timeout)
    result = data.get("result")
    if not isinstance(result, dict):
        raise AuditRuntimeError("Qdrant scroll response is missing the result object")
    points = result.get("points")
    if points is None:
        points = []
    if not isinstance(points, list):
        raise AuditRuntimeError("Qdrant scroll response has a non-list points field")
    return points, result.get("next_page_offset")


def _normalise_payload(payload: Any) -> Optional[DocKey]:
    if not isinstance(payload, dict):
        return None
    filename = payload.get("filename")
    if not isinstance(filename, str) or not filename.strip():
        return None
    scope = payload.get("scope")
    if scope is not None and not isinstance(scope, str):
        scope = str(scope)
    if isinstance(scope, str):
        scope = scope.strip() or None
    return filename, scope


def collect_counts(
    base_url: str,
    collection: str,
    *,
    samples: Optional[Sequence[str]] = None,
    max_points: int = DEFAULT_MAX_POINTS,
    timeout: float = REQUEST_TIMEOUT_S,
) -> Dict[str, Any]:
    """Aggregate chunk counts per (filename, scope) across scroll pages.

    ``samples`` restricts the scan to one filename EQ filter per sample.
    ``max_points`` bounds the total number of scanned points; when the bound
    is reached before the scroll ends, ``truncated`` is set.
    """
    if max_points <= 0:
        raise AuditInputError("--max-points must be a positive integer")
    if samples is not None and not samples:
        raise AuditInputError("samples list is empty")

    counts: Dict[DocKey, int] = {}
    audited_points = 0
    unattributed_points = 0
    truncated = False
    scans: List[Optional[str]] = list(samples) if samples is not None else [None]

    for sample in scans:
        flt = (
            {"must": [{"key": "filename", "match": {"value": sample}}]}
            if sample
            else None
        )
        offset: Any = None
        while True:
            remaining = max_points - audited_points
            if remaining <= 0:
                truncated = True
                break
            points, next_offset = scroll_page(
                base_url,
                collection,
                limit=min(SCROLL_LIMIT, remaining),
                offset=offset,
                flt=flt,
                timeout=timeout,
            )
            if not points and next_offset is not None:
                raise AuditRuntimeError(
                    "Qdrant scroll returned an empty page with a "
                    "next_page_offset; pagination would not advance"
                )
            audited_points += len(points)
            for point in points:
                payload = point.get("payload") if isinstance(point, dict) else None
                key = _normalise_payload(payload)
                if key is None:
                    unattributed_points += 1
                    continue
                counts[key] = counts.get(key, 0) + 1
            if next_offset is None:
                break
            offset = next_offset

    return {
        "counts": counts,
        "audited_points": audited_points,
        "unattributed_points": unattributed_points,
        "truncated": truncated,
    }


def _utc_now() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _sorted_counts(
    counts: Dict[DocKey, int],
) -> List[Tuple[DocKey, int]]:
    return sorted(counts.items(), key=lambda item: (item[0][0], item[0][1] or ""))


def build_report(
    *,
    collection: str,
    scan: Dict[str, Any],
    source: Optional[Set[DocKey]],
    samples_mode: bool,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the JSON report from a scan result and an optional source set."""
    counts: Dict[DocKey, int] = scan["counts"]
    docs = [
        {
            "filename": filename,
            "scope": scope,
            "chunk_count": int(chunk_count),
            "in_source": None if source is None else (filename, scope) in source,
        }
        for (filename, scope), chunk_count in _sorted_counts(counts)
    ]

    missing: List[Dict[str, Any]] = []
    extra: List[Dict[str, Any]] = []
    if source is not None:
        missing = [
            {"filename": filename, "scope": scope}
            for filename, scope in sorted(source, key=lambda key: (key[0], key[1] or ""))
            if (filename, scope) not in counts
        ]
        extra = [
            {"filename": filename, "scope": scope, "chunk_count": int(chunk_count)}
            for (filename, scope), chunk_count in _sorted_counts(counts)
            if (filename, scope) not in source
        ]

    if samples_mode:
        mode = "samples"
    elif source is not None:
        mode = "reconcile"
    else:
        mode = "inventory"

    return {
        "collection": collection,
        "generated_at": generated_at or _utc_now(),
        "mode": mode,
        "audited_points": int(scan["audited_points"]),
        "unattributed_points": int(scan["unattributed_points"]),
        "truncated": bool(scan["truncated"]),
        "docs": docs,
        "missing": missing,
        "extra": extra,
        "audit_complete": bool(source is not None and not scan["truncated"]),
    }


def write_report(report: Dict[str, Any], out_path: Path) -> None:
    out_path = Path(out_path)
    parent = out_path.parent
    if parent and not parent.exists():
        raise AuditRuntimeError(f"output directory does not exist: {parent}")
    try:
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise AuditRuntimeError(f"cannot write report {out_path}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Qdrant collection integrity against an RQ registry export "
            "(read-only)."
        )
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Qdrant host (default: QDRANT_HOST env, then localhost).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Qdrant REST port (default: QDRANT_PORT env, then 6333).",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Qdrant collection (default: COLLECTION_NAME env).",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--source",
        default=None,
        help=(
            "RQ registry export: .json array of {filename, scope} or .csv "
            "(filename[,scope]). Use 'none' for a current-state inventory."
        ),
    )
    source_group.add_argument(
        "--samples",
        default=None,
        help=(
            "Audit only these filenames: comma-separated values or @file.json "
            "with a JSON array of filenames."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Path of the JSON report to write.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=DEFAULT_MAX_POINTS,
        help=(
            "Maximum number of points to scan before truncating "
            f"(default: {DEFAULT_MAX_POINTS})."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_dotenv(DOTENV_PATH)
    args = build_parser().parse_args(argv)

    try:
        host = (args.host or os.environ.get("QDRANT_HOST") or "localhost").strip()
        port = args.port if args.port is not None else _env_int("QDRANT_PORT", 6333)
        collection = (args.collection or os.environ.get("COLLECTION_NAME") or "").strip()
        if not collection:
            raise AuditInputError(
                "collection is not configured; pass --collection or set COLLECTION_NAME"
            )
        if not 0 < port < 65536:
            raise AuditInputError(f"--port out of range: {port}")
        if args.max_points <= 0:
            raise AuditInputError("--max-points must be a positive integer")

        samples: Optional[List[str]] = None
        samples_mode = False
        source: Optional[Set[DocKey]] = None
        if args.samples is not None:
            samples = parse_samples(args.samples)
            source = {(filename, None) for filename in samples}
            samples_mode = True
        elif args.source is None or args.source.strip().lower() == "none":
            source = None
        else:
            if not args.source.strip():
                raise AuditInputError("--source requires a file path or 'none'")
            source = set(parse_source_file(Path(args.source)))

        base_url = _base_url(host, port)
        scan = collect_counts(
            base_url,
            collection,
            samples=samples,
            max_points=args.max_points,
        )
        report = build_report(
            collection=collection,
            scan=scan,
            source=source,
            samples_mode=samples_mode,
        )
        write_report(report, args.out)
    except AuditInputError as exc:
        print(f"audit_collection: {exc}", file=sys.stderr)
        return 2
    except AuditRuntimeError as exc:
        print(f"audit_collection: {exc}", file=sys.stderr)
        return 1

    print(
        "audit collection={collection} mode={mode} docs={docs} missing={missing} "
        "extra={extra} audited_points={audited} unattributed={unattributed} "
        "truncated={truncated} audit_complete={complete} out={out}".format(
            collection=report["collection"],
            mode=report["mode"],
            docs=len(report["docs"]),
            missing=len(report["missing"]),
            extra=len(report["extra"]),
            audited=report["audited_points"],
            unattributed=report["unattributed_points"],
            truncated=str(report["truncated"]).lower(),
            complete=str(report["audit_complete"]).lower(),
            out=args.out,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

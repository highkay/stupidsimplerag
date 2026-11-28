#!/usr/bin/env python3
"""Dump grounding regression fixtures from a Qdrant collection (read-only).

The grounding regression set is a handful of production documents whose
chunk payloads pin the tier expectations of /grounding/query. This script
scrolls Qdrant for each sample filename and writes one JSON file per
document under test/fixtures/grounding_regression/.

Only the Qdrant scroll REST API is used: no writes, no application imports,
stdlib only.

Usage:
    python scripts/refresh_regression_fixtures.py \
        --host 192.168.1.11 --port 6333 \
        --collection financial_reports_jina_v5_1024_v2 \
        --out-dir test/fixtures/grounding_regression
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

SAMPLE_FILENAMES = (
    "SSE_600636_20260506_f9133486.md",
    "SZSE_300279_20260506_bb0e93fd.md",
    "SSE_603061_20260506_a13f2430.md",
    "SSE_600636_20260506_93655b54.md",
    "SZSE_300298_20260506_3a9d0ee0.md",
    "SZSE_000680_20260506_1c4b0ba8.md",
    "TELEGRAM_UNK_20260505_66218c23.md",
)

CHUNK_FIELDS = (
    "chunk_index",
    "section_type",
    "is_list_zone",
    "heading_path",
    "original_text",
)


def _base_url(args: argparse.Namespace) -> str:
    if args.url:
        return args.url.rstrip("/")
    scheme = "https" if args.https else "http"
    return f"{scheme}://{args.host}:{args.port}"


def _post_json(url: str, payload: dict, api_key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["api-key"] = api_key
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def scroll_by_filename(
    base_url: str,
    collection: str,
    filename: str,
    *,
    api_key: str | None,
    timeout: float,
) -> list[dict]:
    url = (
        f"{base_url}/collections/{urllib.parse.quote(collection, safe='')}"
        "/points/scroll"
    )
    points: list[dict] = []
    offset = None
    while True:
        payload: dict = {
            "filter": {
                "must": [
                    {"key": "filename", "match": {"value": filename}},
                ]
            },
            "limit": 256,
            "with_payload": True,
            "with_vector": False,
        }
        if offset is not None:
            payload["offset"] = offset
        body = _post_json(url, payload, api_key, timeout)
        result = body.get("result") or {}
        points.extend(result.get("points") or [])
        offset = result.get("next_page_offset")
        if offset is None:
            break
    return points


def _order_key(payload: dict, fallback: int) -> tuple:
    def _int(value, default):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    return (
        _int(payload.get("section_order"), fallback),
        _int(payload.get("block_index"), fallback),
        _int(payload.get("chunk_index"), fallback),
        fallback,
    )


def build_fixture(filename: str, points: list[dict]) -> dict:
    if not points:
        return {"filename": filename, "absent": True}

    rows = []
    for order, point in enumerate(points):
        payload = point.get("payload") or {}
        rows.append((_order_key(payload, order), payload))
    rows.sort(key=lambda item: item[0])

    first = rows[0][1]
    chunks = []
    for _, payload in rows:
        chunks.append(
            {
                "chunk_index": payload.get("chunk_index"),
                "section_type": payload.get("section_type"),
                "is_list_zone": payload.get("is_list_zone"),
                "heading_path": payload.get("heading_path"),
                "original_text": payload.get("original_text") or "",
            }
        )

    return {
        "filename": filename,
        "scope": first.get("scope"),
        "doc_hash": first.get("doc_hash"),
        "date": first.get("date"),
        "doc_summary": first.get("doc_summary") or "",
        "chunks": chunks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default=os.getenv("QDRANT_URL"), help="Full Qdrant base URL"
    )
    parser.add_argument(
        "--host", default=os.getenv("QDRANT_HOST", "localhost"), help="Qdrant host"
    )
    parser.add_argument(
        "--port",
        default=os.getenv("QDRANT_PORT", "6333"),
        help="Qdrant REST port",
    )
    parser.add_argument(
        "--https",
        action="store_true",
        default=os.getenv("QDRANT_HTTPS", "false").lower() in {"1", "true", "yes"},
        help="Use HTTPS when building the URL from --host/--port",
    )
    parser.add_argument(
        "--api-key", default=os.getenv("QDRANT_API_KEY"), help="Qdrant API key"
    )
    parser.add_argument(
        "--collection",
        default=os.getenv("COLLECTION_NAME", "financial_reports_jina_v5_1024_v2"),
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--out-dir",
        default="test/fixtures/grounding_regression",
        help="Directory for per-document fixture JSON files",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Per-request timeout in seconds"
    )
    parser.add_argument(
        "--filename",
        action="append",
        dest="filenames",
        help="Override sample filename (repeatable; defaults to the 7-doc regression set)",
    )
    args = parser.parse_args(argv)

    base_url = _base_url(args)
    filenames = tuple(args.filenames) if args.filenames else SAMPLE_FILENAMES
    os.makedirs(args.out_dir, exist_ok=True)

    failures = 0
    for filename in filenames:
        try:
            points = scroll_by_filename(
                base_url,
                args.collection,
                filename,
                api_key=args.api_key,
                timeout=args.timeout,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            print(f"FAIL {filename}: scroll error: {exc}", file=sys.stderr)
            failures += 1
            continue
        fixture = build_fixture(filename, points)
        target = os.path.join(args.out_dir, f"{filename}.json")
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(fixture, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        if fixture.get("absent"):
            print(f"ABSENT {filename}: 0 points -> {target}")
        else:
            print(f"OK {filename}: chunks={len(fixture['chunks'])} -> {target}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

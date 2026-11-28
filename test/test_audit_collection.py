import json
import os
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_collection  # noqa: E402


def _install_pages(monkeypatch, pages):
    """Patch scroll_page with a deterministic, in-memory page sequence."""
    calls = []

    def fake_scroll(
        base_url,
        collection,
        *,
        limit,
        offset=None,
        flt=None,
        timeout=audit_collection.REQUEST_TIMEOUT_S,
    ):
        calls.append(
            {
                "base_url": base_url,
                "collection": collection,
                "limit": limit,
                "offset": offset,
                "flt": flt,
                "timeout": timeout,
            }
        )
        if len(calls) > len(pages):
            raise AssertionError("scroll_page called past the last scripted page")
        return pages[len(calls) - 1]

    monkeypatch.setattr(audit_collection, "scroll_page", fake_scroll)
    return calls


def _forbid_network(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("network access is not allowed in unit tests")

    monkeypatch.setattr(audit_collection, "scroll_page", fail)


def test_scroll_page_sends_only_filename_scope_payload(monkeypatch):
    captured = {}

    def fake_post(base_url, path, payload, timeout=audit_collection.REQUEST_TIMEOUT_S):
        captured.update(
            base_url=base_url, path=path, payload=payload, timeout=timeout
        )
        return {
            "result": {
                "points": [{"id": 1, "payload": {"filename": "a.md"}}],
                "next_page_offset": "next-page",
            }
        }

    monkeypatch.setattr(audit_collection, "http_post_json", fake_post)

    points, next_offset = audit_collection.scroll_page(
        "http://qdrant:6333",
        "reports",
        limit=audit_collection.SCROLL_LIMIT,
        flt={"must": [{"key": "filename", "match": {"value": "a.md"}}]},
    )

    assert captured["path"] == "/collections/reports/points/scroll"
    assert captured["payload"]["limit"] == 256
    assert captured["payload"]["with_payload"] == ["filename", "scope"]
    assert captured["payload"]["with_vector"] is False
    assert captured["payload"]["filter"] == {
        "must": [{"key": "filename", "match": {"value": "a.md"}}]
    }
    assert "offset" not in captured["payload"]
    assert captured["timeout"] == 30.0
    assert points == [{"id": 1, "payload": {"filename": "a.md"}}]
    assert next_offset == "next-page"


def test_collect_counts_aggregates_distinct_docs_across_pages(monkeypatch):
    pages = [
        (
            [
                {"payload": {"filename": "a.md"}},
                {"payload": {"filename": "a.md", "scope": None}},
            ],
            "offset-2",
        ),
        (
            [
                {"payload": {"filename": "a.md"}},
                {"payload": {"filename": "b.md", "scope": "reports/2025"}},
            ],
            None,
        ),
    ]
    calls = _install_pages(monkeypatch, pages)

    scan = audit_collection.collect_counts(
        "http://qdrant:6333", "reports", max_points=1000
    )

    assert scan["counts"] == {
        ("a.md", None): 3,
        ("b.md", "reports/2025"): 1,
    }
    assert scan["audited_points"] == 4
    assert scan["unattributed_points"] == 0
    assert scan["truncated"] is False
    assert len(calls) == 2
    assert calls[0]["limit"] == 256
    assert calls[0]["offset"] is None
    assert calls[1]["offset"] == "offset-2"


def test_max_points_guard_truncates_and_marks_report_incomplete(monkeypatch):
    pages = [
        (
            [
                {"payload": {"filename": "a.md"}},
                {"payload": {"filename": "a.md"}},
            ],
            "offset-2",
        ),
        ([{"payload": {"filename": "b.md"}}], "offset-3"),
    ]
    calls = _install_pages(monkeypatch, pages)

    scan = audit_collection.collect_counts(
        "http://qdrant:6333", "reports", max_points=3
    )
    report = audit_collection.build_report(
        collection="reports",
        scan=scan,
        source={("a.md", None), ("b.md", None)},
        samples_mode=False,
    )

    assert scan["truncated"] is True
    assert scan["audited_points"] == 3
    assert len(calls) == 2
    assert [call["limit"] for call in calls] == [3, 1]
    assert report["truncated"] is True
    assert report["audit_complete"] is False
    assert report["audited_points"] == 3


def test_report_computes_missing_extra_and_in_source():
    scan = {
        "counts": {
            ("z.md", None): 1,
            ("b.md", "reports/2025"): 3,
            ("a.md", None): 2,
        },
        "audited_points": 6,
        "unattributed_points": 0,
        "truncated": False,
    }

    report = audit_collection.build_report(
        collection="reports",
        scan=scan,
        source={("a.md", None), ("b.md", "reports/2025"), ("gone.md", None)},
        samples_mode=False,
        generated_at="2026-11-28T00:00:00Z",
    )

    assert report["collection"] == "reports"
    assert report["generated_at"] == "2026-11-28T00:00:00Z"
    assert report["mode"] == "reconcile"
    assert report["missing"] == [{"filename": "gone.md", "scope": None}]
    assert report["extra"] == [
        {"filename": "z.md", "scope": None, "chunk_count": 1}
    ]
    assert report["docs"] == [
        {"filename": "a.md", "scope": None, "chunk_count": 2, "in_source": True},
        {
            "filename": "b.md",
            "scope": "reports/2025",
            "chunk_count": 3,
            "in_source": True,
        },
        {"filename": "z.md", "scope": None, "chunk_count": 1, "in_source": False},
    ]
    assert report["audit_complete"] is True


def test_parse_source_csv_with_header_and_bom(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "\ufefffilename,scope\na.md,\nb.md,reports/2025\n",
        encoding="utf-8",
    )

    assert audit_collection.parse_source_file(source) == [
        ("a.md", None),
        ("b.md", "reports/2025"),
    ]


def test_parse_source_csv_rejects_empty_filename(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("filename,scope\n,reports/2025\n", encoding="utf-8")

    with pytest.raises(audit_collection.AuditInputError, match="filename"):
        audit_collection.parse_source_file(source)


def test_parse_samples_json_file(tmp_path):
    samples = tmp_path / "samples.json"
    samples.write_text('["a.md", "b.md"]', encoding="utf-8")

    assert audit_collection.parse_samples(f"@{samples}") == ["a.md", "b.md"]


def test_load_dotenv_reads_values_without_overriding_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AUDIT_TEST_PLAIN=value\n"
        "AUDIT_TEST_QUOTED='spaced value'\n"
        "export AUDIT_TEST_EXPORTED=yes # inline comment\n"
        "AUDIT_TEST_KEEP=from-file\n",
        encoding="utf-8",
    )
    for name in ("AUDIT_TEST_PLAIN", "AUDIT_TEST_QUOTED", "AUDIT_TEST_EXPORTED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUDIT_TEST_KEEP", "from-env")

    audit_collection.load_dotenv(env_file)

    assert os.environ["AUDIT_TEST_PLAIN"] == "value"
    assert os.environ["AUDIT_TEST_QUOTED"] == "spaced value"
    assert os.environ["AUDIT_TEST_EXPORTED"] == "yes"
    assert os.environ["AUDIT_TEST_KEEP"] == "from-env"


def test_main_inventory_with_source_none_marks_audit_incomplete(
    tmp_path, capsys, monkeypatch
):
    _install_pages(
        monkeypatch,
        [([{"payload": {"filename": "a.md"}}], None)],
    )
    out = tmp_path / "audit.json"

    rc = audit_collection.main(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "6333",
            "--collection",
            "reports",
            "--source",
            "none",
            "--out",
            str(out),
        ]
    )

    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["collection"] == "reports"
    assert data["mode"] == "inventory"
    assert data["audit_complete"] is False
    assert data["missing"] == []
    assert data["extra"] == []
    assert data["docs"] == [
        {"filename": "a.md", "scope": None, "chunk_count": 1, "in_source": None}
    ]
    assert data["generated_at"].endswith("Z")
    stdout = capsys.readouterr().out
    assert "audit collection=reports mode=inventory" in stdout
    assert "audit_complete=false" in stdout


@pytest.mark.parametrize(
    ("contents", "expected_message"),
    [
        ("{not json", "not valid JSON"),
        ('{"filename": "a.md"}', "JSON array"),
        ('[{"scope": "x"}]', "filename must be a non-empty string"),
        ("[]", "contains no documents"),
    ],
)
def test_main_rejects_malformed_source_with_exit_2(
    tmp_path, capsys, monkeypatch, contents, expected_message
):
    _forbid_network(monkeypatch)
    source = tmp_path / "source.json"
    source.write_text(contents, encoding="utf-8")
    out = tmp_path / "audit.json"

    rc = audit_collection.main(
        [
            "--collection",
            "reports",
            "--source",
            str(source),
            "--out",
            str(out),
        ]
    )

    captured = capsys.readouterr()
    assert rc == 2
    assert expected_message in captured.err
    assert "Traceback" not in captured.err
    assert not out.exists()


def test_main_rejects_missing_source_file_with_exit_2(tmp_path, capsys, monkeypatch):
    _forbid_network(monkeypatch)
    out = tmp_path / "audit.json"

    rc = audit_collection.main(
        [
            "--collection",
            "reports",
            "--source",
            str(tmp_path / "nope.json"),
            "--out",
            str(out),
        ]
    )

    assert rc == 2
    assert "not found" in capsys.readouterr().err
    assert not out.exists()


def test_main_rejects_non_positive_max_points(tmp_path, capsys, monkeypatch):
    _forbid_network(monkeypatch)
    out = tmp_path / "audit.json"

    rc = audit_collection.main(
        [
            "--collection",
            "reports",
            "--source",
            "none",
            "--max-points",
            "0",
            "--out",
            str(out),
        ]
    )

    assert rc == 2
    assert "--max-points" in capsys.readouterr().err
    assert not out.exists()


def test_main_samples_mode_reports_present_and_missing(tmp_path, capsys, monkeypatch):
    known = {"a.md": 2, "b.md": 3}
    calls = []

    def fake_scroll(
        base_url,
        collection,
        *,
        limit,
        offset=None,
        flt=None,
        timeout=audit_collection.REQUEST_TIMEOUT_S,
    ):
        filename = flt["must"][0]["match"]["value"]
        calls.append(filename)
        if filename not in known or offset is not None:
            return [], None
        return [{"payload": {"filename": filename}} for _ in range(known[filename])], None

    monkeypatch.setattr(audit_collection, "scroll_page", fake_scroll)
    out = tmp_path / "audit.json"

    rc = audit_collection.main(
        [
            "--collection",
            "reports",
            "--samples",
            "a.md,b.md,TELEGRAM_UNK_20260505_66218c23.md",
            "--out",
            str(out),
        ]
    )

    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["mode"] == "samples"
    assert [(doc["filename"], doc["chunk_count"]) for doc in data["docs"]] == [
        ("a.md", 2),
        ("b.md", 3),
    ]
    assert data["missing"] == [
        {"filename": "TELEGRAM_UNK_20260505_66218c23.md", "scope": None}
    ]
    assert data["extra"] == []
    assert data["audit_complete"] is True
    assert calls == ["a.md", "b.md", "TELEGRAM_UNK_20260505_66218c23.md"]

import json
from pathlib import Path

from apdf.pipeline import read_documents, run_filter, write_stats


SAMPLE = Path(__file__).parent.parent / "data" / "sample" / "docs.jsonl"


def test_sample_pipeline(tmp_path):
    output = tmp_path / "kept.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    stats_path = tmp_path / "stats.json"

    stats = run_filter(read_documents(SAMPLE), output, decisions)
    write_stats(stats_path, stats)

    assert stats.documents_seen == 7
    assert stats.documents_dropped >= 3
    assert stats.documents_kept >= 1
    assert 0 < stats.retention_rate < 1

    kept = [json.loads(line) for line in output.read_text().splitlines()]
    records = [json.loads(line) for line in decisions.read_text().splitlines()]
    assert len(kept) == stats.documents_kept
    assert len(records) == stats.documents_seen
    assert json.loads(stats_path.read_text())["documents_seen"] == 7


def test_decisions_include_reasons(tmp_path):
    decisions = tmp_path / "decisions.jsonl"
    run_filter(read_documents(SAMPLE), tmp_path / "kept.jsonl", decisions)
    records = [json.loads(line) for line in decisions.read_text().splitlines()]
    assert all(record["reason"] for record in records)

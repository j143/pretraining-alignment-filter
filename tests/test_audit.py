import csv

import pytest

from apdf.evaluation.audit import (
    precision_report,
    read_labels,
    sample_documents,
    wilson_interval,
    write_audit_csv,
)
from apdf.schema import Document


def docs(n):
    return [Document(f"d{i}", f"text number {i}", source="s") for i in range(n)]


def test_wilson_interval_matches_known_value():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.237, abs=0.002)
    assert high == pytest.approx(0.763, abs=0.002)


def test_wilson_interval_handles_empty_and_extremes():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(0, 20)
    assert low == 0.0 and 0.1 < high < 0.2


def test_sample_is_deterministic_and_sized():
    first = sample_documents(docs(50), 10, seed=1)
    second = sample_documents(docs(50), 10, seed=1)
    assert [d.id for d in first] == [d.id for d in second]
    assert len(first) == 10
    assert [d.id for d in first] != [d.id for d in sample_documents(docs(50), 10, seed=2)]


def test_csv_roundtrip_and_labels(tmp_path):
    path = tmp_path / "audit.csv"
    write_audit_csv(path, docs(4), {"d0": {"document_id": "d0", "keep": False}})
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert len(rows) == 4 and "keep" in rows[0]["decision"]
    for row, label in zip(rows, ["1", "no", "", "Y"]):
        row["label"] = label
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    labels = read_labels(path)
    assert labels == {"d0": True, "d1": False, "d2": None, "d3": True}


def test_precision_report_excludes_unlabeled():
    report = precision_report({"a": True, "b": False, "c": None, "d": True})
    assert report["labeled"] == 3 and report["unlabeled"] == 1
    assert report["precision"] == pytest.approx(2 / 3)


def test_unknown_label_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("id,source,label,category,notes,snippet,decision\nd0,s,maybe,,,x,{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized label"):
        read_labels(path)

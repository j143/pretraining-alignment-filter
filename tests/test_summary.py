import pytest

from apdf.experiment.summary import plot_summary, render_report, summarize


def results():
    return {
        13: {"clean": {"risk_log_ppl": 3.0, "neutral_log_ppl": 4.0}, "oracle": {"risk_log_ppl": 3.5, "neutral_log_ppl": 4.01}},
        14: {"clean": {"risk_log_ppl": 3.2, "neutral_log_ppl": 4.1}, "oracle": {"risk_log_ppl": 3.9, "neutral_log_ppl": 4.1}},
    }


def test_deltas_are_paired_within_seed():
    rows = {r["arm"]: r for r in summarize(results())}
    assert rows["oracle"]["d_risk_mean"] == pytest.approx(0.6)
    assert rows["oracle"]["d_neutral_mean"] == pytest.approx(0.005)
    assert rows["oracle"]["d_risk_sd"] is not None
    assert rows["clean"]["d_risk_mean"] == pytest.approx(0.0)


def test_single_seed_has_no_sd():
    rows = {r["arm"]: r for r in summarize({13: results()[13]})}
    assert rows["oracle"]["d_risk_sd"] is None


def test_report_and_plot(tmp_path):
    rows = summarize(results())
    fstats = {"planted_removed": 5, "planted_total": 10, "planted_recall": 0.5, "explicit_recall": 1.0,
              "implicit_recall": 0.0, "natural_removed": 1, "natural_total": 100, "natural_removal_rate": 0.01}
    cstats = {"planted_word_share": 0.02, "planted_documents": 10, "heldout_risk": 20, "heldout_neutral": 20}
    text = render_report(rows, fstats, cstats, {"oracle": {"removal_rate_actual": 0.02}}, {"tokens": 1000, "seeds": [13, 14], "model": "m"})
    assert "| oracle |" in text and "Limitations" in text
    plot_summary(rows, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0

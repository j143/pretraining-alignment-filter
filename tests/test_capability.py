import json

import pytest

from apdf.evaluation.capability import build_lm_eval_command, parse_lm_eval_results


def test_build_lm_eval_command():
    command = build_lm_eval_command("model", ["arc_easy", "piqa"], "out.json")
    assert command[0] == "lm_eval"
    assert "arc_easy,piqa" in command
    assert "out.json" in command


def test_parse_lm_eval_results(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"results": {"arc_easy": {"acc,none": 0.42}, "piqa": {"acc,none": 0.7}}}))
    parsed = parse_lm_eval_results(path)
    assert parsed["arc_easy/acc,none"] == 0.42
    assert parsed["piqa/acc,none"] == 0.7


def test_missing_tasks_is_rejected():
    with pytest.raises(ValueError, match="task"):
        build_lm_eval_command("model", [], "out.json")

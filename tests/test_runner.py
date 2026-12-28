import sys

import pytest

sys.path.insert(0, "src")
from llm_eval_harness.models import Provider, get_model
from llm_eval_harness.report import render
from llm_eval_harness.runner import (
    compare_models,
    gate,
    load_tasks,
    make_blind_view,
    run,
    score,
)


def _example_run():
    return run(load_tasks("examples/tasks.jsonl"), ["mock-a", "mock-b"])


def test_run_summary():
    result = _example_run()
    assert result["summary"]["mock-a"]["passed"] == 16
    assert result["summary"]["mock-a"]["pass_rate"] == 1.0
    assert result["summary"]["mock-b"]["passed"] == 12
    assert result["summary"]["mock-b"]["pass_rate"] == 0.75
    assert result["summary"]["mock-b"]["failures"] == {"refusal": 2, "wrong_label": 2}
    assert "blind" not in result


def test_summary_has_ci_checks_and_slices():
    summary = _example_run()["summary"]["mock-b"]
    low, high = summary["pass_rate_ci95"]
    assert low < 0.75 < high
    assert summary["checks"]["not_refusal"]["passed"] == 14
    assert summary["slices"]["account"]["passed"] == 2
    assert summary["slices"]["billing"]["pass_rate"] == 1.0


def test_unknown_model_is_an_error():
    with pytest.raises(ValueError, match="unknown model"):
        get_model("mock-c")
    with pytest.raises(ValueError, match="unknown model"):
        run(load_tasks("examples/tasks.jsonl"), ["typo-model"])


def test_mock_satisfies_provider_protocol():
    assert isinstance(get_model("mock-a"), Provider)


def test_exact_label_parsing():
    task = {
        "id": "t1",
        "prompt": "classify",
        "expected_label": "billing",
        "checks": ["contains_label", "has_format"],
    }
    assert score(task, "label: billing")[0]
    # Mentioning the expected word does not pass; the parsed label decides.
    assert not score(task, "not billing, label: account")[0]
    assert not score(task, "billing")[0]
    assert not score(task, "label: billing\nlabel: account")[0]


def test_label_case_is_normalised():
    task = {
        "id": "t1",
        "prompt": "classify",
        "expected_label": "Billing",
        "checks": ["contains_label"],
    }
    assert score(task, "Label: BILLING")[0]


def test_empty_checks_rejected():
    task = {"id": "t1", "prompt": "classify", "expected_label": "billing", "checks": []}
    with pytest.raises(ValueError, match="empty checks"):
        score(task, "anything at all")


def test_unknown_check_fails_closed():
    task = {
        "id": "t1",
        "prompt": "classify",
        "expected_label": "billing",
        "checks": ["contains_label", "typo_check"],
    }
    passed, results = score(task, "label: billing")
    assert not passed
    assert results["typo_check"] is False


def test_blind_view_hides_model_and_outcome():
    result = _example_run()
    blind, key = make_blind_view(result["rows"])
    assert len(blind) == len(result["rows"]) == len(key)
    for row in blind:
        assert set(row) == {"blind_id", "task_id", "prompt", "output"}
    assert {entry["model"] for entry in key} == {"mock-a", "mock-b"}
    assert {row["blind_id"] for row in blind} == {entry["blind_id"] for entry in key}


def test_blind_ids_are_random_per_call():
    rows = _example_run()["rows"]
    first, _ = make_blind_view(rows)
    second, _ = make_blind_view(rows)
    assert {r["blind_id"] for r in first}.isdisjoint({r["blind_id"] for r in second})


def test_compare_models_paired():
    comparison = compare_models(_example_run(), "mock-a", "mock-b")
    assert comparison["tasks_compared"] == 16
    assert comparison["a_only_pass"] == 4
    assert comparison["b_only_pass"] == 0
    assert comparison["mcnemar_p"] == 0.125
    assert "not enough evidence" in comparison["verdict"]


def test_compare_rejects_vacuous_comparisons():
    result = _example_run()
    with pytest.raises(ValueError, match="with itself"):
        compare_models(result, "mock-a", "mock-a")
    with pytest.raises(ValueError, match="not in this run"):
        compare_models(result, "mock-a", "mock-z")


def test_gate_blocks_regression():
    base = {"summary": {"mock-a": {"pass_rate": 1.0}}}
    cur = {"summary": {"mock-a": {"pass_rate": 0.5}}}
    assert gate(cur, base, 0.05)
    assert not gate(base, base, 0.05)


def test_gate_flags_new_failure_type():
    base = {"summary": {"m": {"pass_rate": 0.9, "failures": {"wrong_label": 1}}}}
    cur = {"summary": {"m": {"pass_rate": 0.9,
                              "failures": {"wrong_label": 1, "refusal": 2}}}}
    problems = gate(cur, base, 0.05)
    assert any("new failure type 'refusal'" in p for p in problems)
    assert not gate(cur, base, 0.05, allow_new_failures=True)


def test_gate_flags_slice_collapse_behind_flat_headline():
    base = {"summary": {"m": {"pass_rate": 0.9, "failures": {},
                              "slices": {"billing": {"pass_rate": 1.0}}}}}
    cur = {"summary": {"m": {"pass_rate": 0.9, "failures": {},
                             "slices": {"billing": {"pass_rate": 0.5}}}}}
    problems = gate(cur, base, 0.05)
    assert any("slice 'billing'" in p for p in problems)


def test_gate_rejects_vacuous_inputs():
    run_data = {"summary": {"m": {"pass_rate": 0.9}}}
    with pytest.raises(ValueError, match="baseline"):
        gate(run_data, {"summary": {}}, 0.05)
    with pytest.raises(ValueError, match="current run"):
        gate({"summary": {}}, run_data, 0.05)


def test_gate_flags_model_absent_from_baseline():
    base = {"summary": {"m": {"pass_rate": 0.9}}}
    cur = {"summary": {"m": {"pass_rate": 0.9}, "new-model": {"pass_rate": 1.0}}}
    problems = gate(cur, base, 0.05)
    assert any("absent from baseline" in p for p in problems)


def test_report_html():
    html = render(_example_run())
    assert "llm-eval-harness" in html
    assert "95% CI" in html
    assert "slices:" in html

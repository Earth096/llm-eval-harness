import sys

sys.path.insert(0, "src")
from prodevals.report import render
from prodevals.runner import compare_models, gate, load_tasks, run


def _example_run():
    return run(load_tasks("examples/tasks.jsonl"), ["mock-a", "mock-b"])


def test_run_summary():
    result = _example_run()
    assert result["summary"]["mock-a"]["pass_rate"] == 1.0
    assert result["summary"]["mock-b"]["pass_rate"] == 0.75
    assert result["summary"]["mock-b"]["failures"] == {"refusal": 2, "wrong_label": 2}


def test_summary_has_ci_checks_and_slices():
    summary = _example_run()["summary"]["mock-b"]
    low, high = summary["pass_rate_ci95"]
    assert low < 0.75 < high
    assert summary["checks"]["not_refusal"]["passed"] == 14
    assert summary["slices"]["account"]["passed"] == 2
    assert summary["slices"]["billing"]["pass_rate"] == 1.0


def test_blind_hides_model():
    result = run(load_tasks("examples/tasks.jsonl"), ["mock-a"])
    assert all("model" not in r for r in result["blind"])


def test_compare_models_paired():
    comparison = compare_models(_example_run(), "mock-a", "mock-b")
    assert comparison["tasks_compared"] == 16
    assert comparison["a_only_pass"] == 4
    assert comparison["b_only_pass"] == 0
    assert comparison["mcnemar_p"] == 0.125
    assert "not enough evidence" in comparison["verdict"]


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


def test_report_html():
    html = render(_example_run())
    assert "prod evals" in html
    assert "95% CI" in html
    assert "slices:" in html

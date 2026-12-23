import sys; sys.path.insert(0,"src")
from prodevals.runner import run,gate,load_tasks
from prodevals.report import render

def test_run_summary():
    result=run(load_tasks("examples/tasks.jsonl"),["mock-a","mock-b"])
    assert result["summary"]["mock-a"]["pass_rate"]==1.0
    assert result["summary"]["mock-b"]["pass_rate"]<1.0
    assert result["summary"]["mock-b"]["failures"]

def test_blind_hides_model():
    result=run(load_tasks("examples/tasks.jsonl"),["mock-a"])
    assert all("model" not in r for r in result["blind"])

def test_gate_blocks_regression():
    base={"summary":{"mock-a":{"pass_rate":1.0}}}
    cur={"summary":{"mock-a":{"pass_rate":0.5}}}
    assert gate(cur,base,0.05)
    assert not gate(base,base,0.05)

def test_report_html():
    result=run(load_tasks("examples/tasks.jsonl"),["mock-a"])
    assert "prod evals" in render(result)

"""Single-file HTML report. All model output is escaped."""

import html
from typing import Any


def _pct(rate: float) -> str:
    return f"{rate:.0%}"


def render(run: dict[str, Any]) -> str:
    cards = ""
    for model, s in run["summary"].items():
        fails = ", ".join(f"{k}: {v}" for k, v in s.get("failures", {}).items()) or "none"
        ci = s.get("pass_rate_ci95")
        ci_text = f" (95% CI {_pct(ci[0])} to {_pct(ci[1])})" if ci else ""
        checks = ", ".join(
            f"{name} {_pct(c['pass_rate'])}" for name, c in s.get("checks", {}).items()
        )
        slices = ", ".join(
            f"{label} {sl['passed']}/{sl['total']}"
            for label, sl in s.get("slices", {}).items()
        )
        latency = s.get("latency_ms")
        latency_text = (
            f"latency mean {latency['mean']:.0f} ms, p95 {latency['p95']:.0f} ms"
            if latency
            else ""
        )
        usage = s.get("usage")
        usage_text = (
            f"tokens {usage['total_tokens']} total "
            f"({usage['prompt_tokens']} prompt, {usage['completion_tokens']} completion)"
            if usage
            else ""
        )
        cards += (
            f"<section><h2>{html.escape(model)}</h2>"
            f"<p>{s['passed']}/{s['total']} passed ({_pct(s['pass_rate'])}){ci_text}</p>"
            f"<p>failures: {html.escape(fails)}</p>"
            + (f"<p>checks: {html.escape(checks)}</p>" if checks else "")
            + (f"<p>slices: {html.escape(slices)}</p>" if slices else "")
            + (f"<p>{html.escape(latency_text)}</p>" if latency_text else "")
            + (f"<p>{html.escape(usage_text)}</p>" if usage_text else "")
            + "</section>"
        )
    rows = ""
    for r in run["rows"]:
        rows += (
            f"<tr><td>{html.escape(r['task_id'])}</td>"
            f"<td>{html.escape(r['model'])}</td>"
            f"<td>{'pass' if r['passed'] else 'fail'}</td>"
            f"<td>{html.escape(r['failure'] or '-')}</td>"
            f"<td>{html.escape(r['output'][:120])}</td></tr>"
        )
    return (
        "<!doctype html><html><head><meta charset=utf-8>"
        "<title>llm-eval-harness report</title>"
        "<style>body{font-family:system-ui;margin:40px;max-width:900px}"
        "section{border:1px solid #ddd;padding:16px;margin:12px 0;border-radius:8px}"
        "table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ddd;padding:8px;text-align:left}</style></head>"
        f"<body><h1>llm-eval-harness</h1>{cards}"
        "<table><tr><th>task</th><th>model</th><th>result</th>"
        f"<th>failure</th><th>output</th></tr>{rows}</table></body></html>"
    )

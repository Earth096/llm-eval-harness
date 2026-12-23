import html,json
def render(run):
    cards=""
    for model,s in run["summary"].items():
        fails=", ".join(f"{k}: {v}" for k,v in s["failures"].items()) or "none"
        cards+=f"<section><h2>{html.escape(model)}</h2><p>{s['passed']}/{s['total']} passed ({s['pass_rate']:.0%})</p><p>failures: {html.escape(fails)}</p></section>"
    rows=""
    for r in run["rows"]:
        rows+=f"<tr><td>{html.escape(r['task_id'])}</td><td>{html.escape(r['model'])}</td><td>{'pass' if r['passed'] else 'fail'}</td><td>{html.escape(r['failure'] or '-')}</td><td>{html.escape(r['output'][:120])}</td></tr>"
    return f"""<!doctype html><html><head><meta charset=utf-8><title>prod evals report</title><style>body{{font-family:system-ui;margin:40px;max-width:900px}}section{{border:1px solid #ddd;padding:16px;margin:12px 0;border-radius:8px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:8px;text-align:left}}</style></head><body><h1>prod evals</h1>{cards}<table><tr><th>task</th><th>model</th><th>result</th><th>failure</th><th>output</th></tr>{rows}</table></body></html>"""

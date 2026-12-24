import hashlib
import json
import random
from collections import Counter

from .models import get_model
from .stats import mcnemar_exact, wilson_interval
from .taxonomy import classify_failure


def load_tasks(path):
    tasks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def score(task, output):
    checks = task.get("checks", ["contains_label"])
    o = output.lower()
    results = {}
    for c in checks:
        if c == "contains_label":
            results[c] = task.get("expected_label", "") in o
        elif c == "has_format":
            results[c] = "label:" in o
        elif c == "not_refusal":
            results[c] = "cannot help" not in o
        elif c == "concise":
            results[c] = len(output.split()) <= 80
        else:
            # An unknown check failing closed is deliberate: a typo in a
            # task file should show up as a failure, not silently pass.
            results[c] = False
    return all(results.values()), results


def _rate_block(rows):
    total = len(rows)
    passed = sum(r["passed"] for r in rows)
    low, high = wilson_interval(passed, total)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0,
        "pass_rate_ci95": [round(low, 4), round(high, 4)],
    }


def _summarise(rows):
    summary = _rate_block(rows)
    summary["failures"] = dict(Counter(r["failure"] for r in rows if r["failure"]))

    # Per-check rates: which check is actually failing, not just that
    # something did. A format problem and a wrong-label problem need
    # different fixes.
    check_names = sorted({c for r in rows for c in r["checks"]})
    summary["checks"] = {}
    for name in check_names:
        checked = [r for r in rows if name in r["checks"]]
        summary["checks"][name] = _rate_block(
            [{"passed": r["checks"][name]} for r in checked]
        )

    # Per-label slices: a model can hold its headline rate while quietly
    # collapsing on one category. Slices make that visible.
    labels = sorted({r["expected_label"] for r in rows if r["expected_label"]})
    summary["slices"] = {
        label: _rate_block([r for r in rows if r["expected_label"] == label])
        for label in labels
    }
    return summary


def run(tasks, model_names, seed=7):
    rows = []
    for name in model_names:
        model = get_model(name)
        for task in tasks:
            out = model.generate(task["prompt"])
            passed, checks = score(task, out)
            rows.append({
                "task_id": task["id"],
                "model": name,
                "prompt": task["prompt"],
                "expected_label": task.get("expected_label"),
                "output": out,
                "passed": passed,
                "checks": checks,
                "failure": classify_failure(task, out, passed),
            })

    # Blind view for human review: shuffled, model names removed. The
    # blind_id is a hash so a reviewer can refer to an output without
    # knowing (or leaking) which model produced it.
    blind = [{
        "task_id": r["task_id"],
        "output": r["output"],
        "passed": r["passed"],
        "failure": r["failure"],
        "blind_id": hashlib.sha256((r["model"] + r["task_id"]).encode()).hexdigest()[:8],
    } for r in rows]
    random.Random(seed).shuffle(blind)

    summary = {
        name: _summarise([r for r in rows if r["model"] == name])
        for name in model_names
    }
    return {"summary": summary, "rows": rows, "blind": blind}


def compare_models(run_data, model_a, model_b):
    """Paired comparison of two models that ran the same tasks.

    Headline pass rates invite overclaiming. This aligns rows by task,
    counts wins each way, and runs an exact McNemar test on the tasks
    where the models disagree. The verdict stays cautious when the
    evidence is thin, which on small eval sets is usually.
    """
    by_task = {}
    for r in run_data["rows"]:
        if r["model"] in (model_a, model_b):
            by_task.setdefault(r["task_id"], {})[r["model"]] = r["passed"]

    pairs = [v for v in by_task.values() if model_a in v and model_b in v]
    a_only = sum(1 for v in pairs if v[model_a] and not v[model_b])
    b_only = sum(1 for v in pairs if v[model_b] and not v[model_a])
    both_pass = sum(1 for v in pairs if v[model_a] and v[model_b])
    both_fail = sum(1 for v in pairs if not v[model_a] and not v[model_b])
    p_value = mcnemar_exact(a_only, b_only)

    if a_only == b_only:
        verdict = "no difference on discordant tasks"
    elif p_value < 0.05:
        winner = model_a if a_only > b_only else model_b
        verdict = f"{winner} ahead, and the paired test backs it (p={p_value:.3f})"
    else:
        leader = model_a if a_only > b_only else model_b
        verdict = (
            f"{leader} ahead on points, but {a_only + b_only} discordant tasks "
            f"is not enough evidence to call it (p={p_value:.3f})"
        )

    return {
        "model_a": model_a,
        "model_b": model_b,
        "tasks_compared": len(pairs),
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_p": round(p_value, 4),
        "verdict": verdict,
    }


def gate(current, baseline, max_drop=0.05, allow_new_failures=False):
    """Regression gate against a baseline run. Returns problem strings.

    Three ways to fail: headline pass rate drops too far, a failure type
    appears that the baseline never had (a new way of breaking, even at
    the same pass rate), or one label slice collapses while the headline
    holds. Old baselines without slices still work; those checks just
    have nothing to compare against.
    """
    problems = []
    for model, base in baseline.get("summary", {}).items():
        cur = current.get("summary", {}).get(model)
        if not cur:
            problems.append(f"{model}: missing in current run")
            continue

        drop = base["pass_rate"] - cur["pass_rate"]
        if drop > max_drop:
            problems.append(
                f"{model}: pass rate dropped {drop:.2%} "
                f"({base['pass_rate']:.2%} -> {cur['pass_rate']:.2%})"
            )

        if not allow_new_failures:
            new_failures = sorted(set(cur.get("failures", {})) - set(base.get("failures", {})))
            for failure in new_failures:
                problems.append(
                    f"{model}: new failure type '{failure}' "
                    f"({cur['failures'][failure]} cases, none in baseline)"
                )

        for label, base_slice in base.get("slices", {}).items():
            cur_slice = cur.get("slices", {}).get(label)
            if not cur_slice:
                problems.append(f"{model}: slice '{label}' missing in current run")
                continue
            slice_drop = base_slice["pass_rate"] - cur_slice["pass_rate"]
            if slice_drop > max_drop and drop <= max_drop:
                # Only call out the slice when the headline did not already
                # fail; otherwise it is the same regression twice.
                problems.append(
                    f"{model}: slice '{label}' dropped {slice_drop:.2%} "
                    f"({base_slice['pass_rate']:.2%} -> {cur_slice['pass_rate']:.2%}) "
                    f"while headline held"
                )
    return problems

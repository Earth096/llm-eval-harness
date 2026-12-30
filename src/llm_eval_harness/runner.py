"""Task loading, scoring, blind views, paired comparison and the gate."""

import hashlib
import json
import random
import secrets
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .models import Generation, get_model
from .stats import mcnemar_exact, wilson_interval
from .taxonomy import MAX_CONCISE_WORDS, classify_failure, normalise_label, parse_label

Task = dict[str, Any]
Row = dict[str, Any]

KNOWN_CHECKS: tuple[str, ...] = (
    "concise",
    "contains_label",
    "has_format",
    "not_refusal",
)


def _validate_task(task: Task, where: str) -> None:
    if not task.get("id"):
        raise ValueError(f"{where}: task is missing an id")
    if not task.get("prompt"):
        raise ValueError(f"{where}: task {task['id']!r} is missing a prompt")
    checks = task.get("checks", ["contains_label"])
    if not isinstance(checks, list) or not checks:
        raise ValueError(
            f"{where}: task {task['id']!r} has an empty checks list; "
            "a task with no checks would pass any output"
        )
    if "contains_label" in checks and not normalise_label(task.get("expected_label")):
        raise ValueError(
            f"{where}: task {task['id']!r} uses contains_label "
            "but has no expected_label"
        )


def load_tasks(path: str) -> list[Task]:
    tasks: list[Task] = []
    seen_ids: set[str] = set()
    with open(path) as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            _validate_task(task, f"{path}:{line_number}")
            if task["id"] in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate task id {task['id']!r}")
            seen_ids.add(task["id"])
            tasks.append(task)
    if not tasks:
        raise ValueError(f"{path}: no tasks found")
    return tasks


def score(task: Task, output: str) -> tuple[bool, dict[str, bool]]:
    """Score one output. Unknown checks fail closed; empty checks raise."""
    _validate_task(task, "score")
    checks: list[str] = task.get("checks", ["contains_label"])
    parsed = parse_label(output)
    expected = normalise_label(task.get("expected_label"))
    text = output.lower()
    results: dict[str, bool] = {}
    for check in checks:
        if check == "contains_label":
            # Exact parsed label, case-normalised on both sides. Mentioning
            # the expected word somewhere in the output does not pass.
            results[check] = parsed is not None and parsed == expected
        elif check == "has_format":
            results[check] = parsed is not None
        elif check == "not_refusal":
            results[check] = "cannot help" not in text and "can't help" not in text
        elif check == "concise":
            results[check] = len(output.split()) <= MAX_CONCISE_WORDS
        else:
            # An unknown check failing closed is deliberate: a typo in a
            # task file should show up as a failure, not silently pass.
            results[check] = False
    return all(results.values()), results


def _rate_block(rows: list[Row]) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    low, high = wilson_interval(passed, total)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0,
        "pass_rate_ci95": [round(low, 4), round(high, 4)],
    }


def _summarise(rows: list[Row]) -> dict[str, Any]:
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

    # Latency is measured for every provider, mocks included, so the
    # shape never changes between offline and live runs. Nearest-rank
    # p95: on 16 tasks that is simply the second slowest, which is the
    # honest reading of a tail that small.
    latencies = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)
    if latencies:
        rank = max(1, -(-95 * len(latencies) // 100))
        summary["latency_ms"] = {
            "mean": round(sum(latencies) / len(latencies), 1),
            "p95": round(latencies[rank - 1], 1),
            "max": round(latencies[-1], 1),
        }

    # Token totals only when the provider reported usage. There is no
    # pricing table here: prices change faster than this repo would,
    # and a stale cost number is worse than an honest token count.
    usage_rows = [r["usage"] for r in rows if r.get("usage")]
    if usage_rows:
        summary["usage"] = {
            key: sum(u.get(key, 0) for u in usage_rows)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        summary["usage"]["rows_with_usage"] = len(usage_rows)
    return summary


def _generate(model: Any, prompt: str) -> tuple[Generation, float]:
    """One completion plus wall-clock latency in milliseconds.

    Providers with generate_detailed report usage and finish reason;
    plain generate providers are wrapped so rows have one shape.
    """
    start = time.perf_counter()
    detailed = getattr(model, "generate_detailed", None)
    if callable(detailed):
        generation = detailed(prompt)
        if not isinstance(generation, Generation):
            raise ValueError(
                f"provider {model.name!r} generate_detailed did not return a Generation"
            )
    else:
        generation = Generation(text=model.generate(prompt))
    return generation, (time.perf_counter() - start) * 1000


def run(tasks: list[Task], model_names: list[str]) -> dict[str, Any]:
    """Run every task against every named model.

    Raises on an unknown model name or an empty task/model list, so a
    misconfigured run cannot produce a clean-looking empty result.
    The result deliberately contains no blind view; see make_blind_view.
    """
    if not tasks:
        raise ValueError("no tasks to run")
    if not model_names:
        raise ValueError("no models named")
    if len(set(model_names)) != len(model_names):
        raise ValueError(f"duplicate model names: {model_names}")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Fingerprint the exact task set, in order. Two runs with the same
    # headline rate on different tasks are not comparable, and the gate
    # cannot tell unless the run says what it ran. Prompts themselves
    # are already in the rows; this is the cheap equality check.
    tasks_sha256 = hashlib.sha256(
        json.dumps(tasks, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    rows: list[Row] = []
    providers: dict[str, str] = {}
    for name in model_names:
        model = get_model(name)
        providers[name] = getattr(model, "identity", f"custom:{name}")
        for task in tasks:
            generation, latency_ms = _generate(model, task["prompt"])
            output = generation.text
            passed, checks = score(task, output)
            row: Row = {
                "task_id": task["id"],
                "model": name,
                "prompt": task["prompt"],
                "expected_label": normalise_label(task.get("expected_label")) or None,
                "output": output,
                "passed": passed,
                "checks": checks,
                "failure": classify_failure(task, output, passed),
                "latency_ms": round(latency_ms, 1),
            }
            if generation.usage:
                row["usage"] = generation.usage
            if generation.finish_reason:
                row["finish_reason"] = generation.finish_reason
            if generation.response_model:
                row["response_model"] = generation.response_model
            if generation.attempts > 1:
                row["attempts"] = generation.attempts
            rows.append(row)
    summary = {
        name: _summarise([r for r in rows if r["model"] == name])
        for name in model_names
    }
    return {
        "run": {
            "started_at": started_at,
            "task_count": len(tasks),
            "tasks_sha256": tasks_sha256,
            "providers": providers,
        },
        "summary": summary,
        "rows": rows,
    }


def make_blind_view(
    rows: list[Row], seed: int | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a blind review sheet plus its separate unblinding key.

    Blind rows carry only a random id, the task id, the prompt and the
    output: no model name, no pass/fail, no failure type, no expected
    label. Ids are random per call (not a hash of model and task, which
    anyone could reverse by trying the known model names). Rows are
    shuffled. The key maps blind ids back to models and must be kept in
    a separate file from the blind sheet; the CLI writes them separately.
    """
    blind: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    used: set[str] = set()
    for row in rows:
        blind_id = secrets.token_hex(8)
        while blind_id in used:
            blind_id = secrets.token_hex(8)
        used.add(blind_id)
        blind.append(
            {
                "blind_id": blind_id,
                "task_id": row["task_id"],
                "prompt": row["prompt"],
                "output": row["output"],
            }
        )
        key.append(
            {"blind_id": blind_id, "task_id": row["task_id"], "model": row["model"]}
        )
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    rng.shuffle(blind)
    return blind, key


def compare_models(
    run_data: dict[str, Any], model_a: str, model_b: str
) -> dict[str, Any]:
    """Paired comparison of two models that ran the same tasks.

    Headline pass rates invite overclaiming. This aligns rows by task,
    counts wins each way, and runs an exact McNemar test on the tasks
    where the models disagree. The verdict stays cautious when the
    evidence is thin, which on small eval sets is usually.

    Comparing a model with itself, or naming a model that is not in the
    run, is an error rather than a vacuous "no difference" result.
    """
    if model_a == model_b:
        raise ValueError(f"cannot compare {model_a!r} with itself")
    present = {r["model"] for r in run_data.get("rows", [])}
    for model in (model_a, model_b):
        if model not in present:
            raise ValueError(
                f"model {model!r} is not in this run; "
                f"models present: {', '.join(sorted(present)) or 'none'}"
            )
    by_task: dict[str, dict[str, bool]] = {}
    for r in run_data["rows"]:
        if r["model"] in (model_a, model_b):
            by_task.setdefault(r["task_id"], {})[r["model"]] = r["passed"]

    pairs = [v for v in by_task.values() if model_a in v and model_b in v]
    if not pairs:
        raise ValueError(f"{model_a!r} and {model_b!r} share no tasks in this run")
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


def gate(
    current: dict[str, Any],
    baseline: dict[str, Any],
    max_drop: float = 0.05,
    allow_new_failures: bool = False,
) -> list[str]:
    """Regression gate against a baseline run. Returns problem strings.

    Three ways to fail: headline pass rate drops too far, a failure type
    appears that the baseline never had (a new way of breaking, even at
    the same pass rate), or one label slice collapses while the headline
    holds. Models present in the current run but absent from the baseline
    are flagged, not ignored. An empty baseline or empty current run is
    an error: a gate with nothing to compare must not pass vacuously.
    """
    base_summary = baseline.get("summary") or {}
    cur_summary = current.get("summary") or {}
    if not base_summary:
        raise ValueError("baseline has no model summaries; refusing to pass vacuously")
    if not cur_summary:
        raise ValueError("current run has no model summaries; refusing to pass vacuously")
    problems: list[str] = []
    # Same model, different tasks, meaningless comparison. Only checked
    # when both sides recorded a fingerprint, so older baselines still
    # gate instead of erroring.
    cur_tasks = (current.get("run") or {}).get("tasks_sha256")
    base_tasks = (baseline.get("run") or {}).get("tasks_sha256")
    if cur_tasks and base_tasks and cur_tasks != base_tasks:
        problems.append(
            "task set differs from baseline (tasks_sha256 mismatch); "
            "pass rates are not comparable"
        )
    for model in sorted(set(cur_summary) - set(base_summary)):
        problems.append(f"{model}: in current run but absent from baseline")
    for model, base in base_summary.items():
        cur = cur_summary.get(model)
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
            new_failures = sorted(
                set(cur.get("failures", {})) - set(base.get("failures", {}))
            )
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

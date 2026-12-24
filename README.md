# llm-eval-harness

Small eval harness I built because LLM-as-judge essays were annoying me.

It runs the same tasks across models, hides which model said what, scores against checks, tags failure types, and fails CI if a new run regresses against a baseline. It also reports how much the numbers can actually support, because most eval sets are far too small for the claims made from them.

## Why

Demos lie. Evals are boring and that is the point. If a prompt or model change breaks 8% of cases, I want CI to tell me before users do. Blind comparison matters too: once you know which model produced an output, you start grading the brand, not the answer.

The other lie is precision. A pass rate from 16 tasks is not a measurement, it is a hint. So every rate here ships with a Wilson confidence interval, and model comparisons are paired by task instead of eyeballing two percentages.

## What it does

- Blind comparison: outputs shuffled, model names hidden in the blind view
- Failure taxonomy: format, missing info, hallucination risk, refusal, too verbose, wrong label
- Per-check and per-label slices, so a collapse in one category cannot hide behind a flat headline rate
- Wilson 95% intervals on every pass rate (16/16 is 81% to 100%, not certainty)
- Paired model comparison with an exact McNemar test on the tasks where models disagree
- Regression gate: fails on a pass-rate drop, a failure type the baseline never had, or a slice collapse
- HTML report: one file, no server
- Offline mock models included, real providers plug in behind the same interface
- CI on Python 3.10 to 3.12, tests plus a full CLI smoke run

## Run it

```bash
PYTHONPATH=src python -m prodevals run examples/tasks.jsonl --models mock-a,mock-b --out results/run.json
PYTHONPATH=src python -m prodevals compare results/run.json --a mock-a --b mock-b
PYTHONPATH=src python -m prodevals report results/run.json --out results/report.html
PYTHONPATH=src python -m prodevals gate results/run.json --baseline examples/baseline.json --max-drop 0.05
PYTHONPATH=src python -m pytest -q
```

## The example, honestly read

The bundled example is 16 classification tasks, 4 per label. mock-a passes 16/16, mock-b passes 12/16. That looks decisive and it is not:

- mock-a: 100%, 95% CI 81% to 100%
- mock-b: 75%, 95% CI 50% to 90%
- Paired: mock-a wins 4 tasks, mock-b wins 0, exact McNemar p = 0.125

Only the 4 discordant tasks carry evidence about which model is better, and 4 coin flips landing the same way happens 1 time in 8 by chance. The compare command says so instead of declaring a winner. If you want a pass rate good to plus or minus 5 points, `tasks_for_margin` in `stats.py` puts it at roughly 385 tasks. Most teams arguing over a 3 point gap on 50 tasks are arguing over noise.

## Design choices

Checks are deterministic where they can be (label present, format valid, length bounded). A model judge is useful for open-ended quality, but it is a terrible first line of defence: it drifts, it flatters fluent nonsense, and it makes regressions hard to attribute. Tradeoff: deterministic checks miss subtle quality problems. That is what sampled human review is for.

Statistics are standard library only. Wilson intervals behave at small n and near 0% or 100% where the normal approximation falls apart, and the exact McNemar test avoids a chi-square approximation on single-digit discordant counts. Unknown checks fail closed: a typo in a task file should show up as a failure, not a silent pass.

## Limits

Mock models only out of the box. No provider adapters, no cost or latency tracking yet. Task format is JSONL, one object per line with prompt, expected label and checks. The intervals assume tasks are independent draws from whatever distribution you care about, which hand-written task sets only roughly are.

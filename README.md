# llm-eval-harness

Small eval harness I built because LLM-as-judge essays were annoying me.

It runs the same tasks across models, hides which model said what, scores against checks, tags failure types, and fails CI if a new run regresses against a baseline.

## Why

Demos lie. Evals are boring and that is the point. If a prompt or model change breaks 8% of cases, I want CI to tell me before users do. Blind comparison matters too: once you know which model produced an output, you start grading the brand, not the answer.

## What it does

- Blind comparison: outputs shuffled, model names hidden in the blind view
- Failure taxonomy: format, missing info, hallucination risk, refusal, too verbose, wrong label
- Regression gate: compare a run to a baseline, exit non-zero if pass rate drops too much
- HTML report: one file, no server
- Offline mock models included, real providers plug in behind the same interface

## Run it

```bash
PYTHONPATH=src python -m prodevals run examples/tasks.jsonl --models mock-a,mock-b --out results/run.json
PYTHONPATH=src python -m prodevals report results/run.json --out results/report.html
PYTHONPATH=src python -m prodevals gate results/run.json --baseline examples/baseline.json --max-drop 0.05
PYTHONPATH=src python -m pytest -q
```

## Design choices

Checks are deterministic where they can be (label present, format valid, length bounded). A model judge is useful for open-ended quality, but it is a terrible first line of defence: it drifts, it flatters fluent nonsense, and it makes regressions hard to attribute. Tradeoff: deterministic checks miss subtle quality problems. That is what sampled human review is for.

## Limits

Mock models only out of the box. No provider adapters, no cost tracking yet. Task format is JSONL, one object per line with prompt, expected label and checks.

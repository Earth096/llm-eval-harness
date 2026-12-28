# llm-eval-harness

LLM evaluation harness: blind model comparison, check-based scoring, failure taxonomy, paired statistics and a regression gate.

## Features

- Blind comparison with shuffled, anonymised outputs
- Failure taxonomy: format, missing information, hallucination risk, refusal, verbosity, wrong label
- Per-check and per-label slices
- Wilson 95% confidence intervals on pass rates
- Exact McNemar test for paired model comparison
- Regression gate on pass-rate drops, new failure types and slice collapse
- Single-file HTML report
- Offline mock models, provider interface for live models

## Usage

```bash
PYTHONPATH=src python -m prodevals run examples/tasks.jsonl --models mock-a,mock-b --out results/run.json
PYTHONPATH=src python -m prodevals compare results/run.json --a mock-a --b mock-b
PYTHONPATH=src python -m prodevals report results/run.json --out results/report.html
PYTHONPATH=src python -m prodevals gate results/run.json --baseline examples/baseline.json --max-drop 0.05
PYTHONPATH=src python -m pytest -q
```

## Design

Deterministic checks cover format, required content and label validity. Model judging is reserved for sampled human-reviewed evaluation where deterministic checks are insufficient. Unknown checks fail closed.

Statistics use the standard library only. Wilson intervals handle small samples and rates near 0% or 100%. McNemar uses discordant task pairs only.

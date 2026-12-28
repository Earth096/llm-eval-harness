# llm-eval-harness

LLM evaluation harness: blind model comparison, check-based scoring, failure taxonomy, paired statistics and a regression gate. Standard library only.

## Honest scope

This repo ships mock models only. There is no live-model adapter in the repo. Models are accessed through a small `Provider` protocol (a `name` and `generate(prompt) -> str`); to evaluate a real model, implement that protocol around its API and register it with `register_provider`. Unknown model names are an error, not a silent fallback, so a typo cannot score as a perfect model.

The example data is synthetic and circular by construction: the prompts contain the label keywords the mock rules look for, so mock-a passes 16/16 and mock-b passes 12/16 by design. Those numbers demonstrate the harness (scoring, slices, statistics, gate), not model quality. The paired comparison of the two mocks gives McNemar p = 0.125, which the tool correctly reports as not enough evidence to call a winner on 16 tasks.

## Features

- Blind comparison: the blind review sheet is a separate file with random ids, shuffled rows, and no model names, pass/fail or expected labels. The unblinding key is written to a third file, kept away from reviewers.
- Exact label parsing: output must contain one `label: <value>` line; mentioning the expected word elsewhere does not pass. Labels are case-normalised.
- Failure taxonomy: format, missing information, refusal, verbosity, wrong label. Deterministic checks cannot detect hallucination, so there is no hallucination category; that needs sampled human review.
- Per-check and per-label slices
- Wilson 95% confidence intervals on pass rates
- Exact McNemar test for paired model comparison
- Regression gate on pass-rate drops, new failure types and slice collapse. An empty baseline, a model missing from either side, or comparing a model with itself is an error rather than a vacuous pass.
- Single-file HTML report with escaped model output
- Tasks with an empty checks list are rejected; unknown checks fail closed.

## Usage

Install, then use the console script:

```bash
pip install .
llm-eval-harness run examples/tasks.jsonl --models mock-a,mock-b --out results/run.json
llm-eval-harness compare results/run.json --a mock-a --b mock-b
llm-eval-harness report results/run.json --out results/report.html
llm-eval-harness gate results/run.json --baseline examples/baseline.json --max-drop 0.05
```

`run` also writes `results/blind.json` (the blind sheet) and `results/blind-key.json` (the unblinding key) as separate files; use `--blind-out` and `--blind-key-out` to change those paths.

Without installing, from the repo root:

```bash
PYTHONPATH=src python -m llm_eval_harness run examples/tasks.jsonl --models mock-a,mock-b --out results/run.json
PYTHONPATH=src python -m pytest -q
```

## Adding a real provider

```python
from llm_eval_harness.models import register_provider


class MyProvider:
    name = "my-model"

    def generate(self, prompt: str) -> str:
        ...  # call the model API, return its full text output


register_provider(MyProvider())
```

## Design

Deterministic checks cover format, required content and label validity. Model judging is reserved for sampled human-reviewed evaluation where deterministic checks are insufficient.

Statistics use the standard library only. Wilson intervals handle small samples and rates near 0% or 100%. McNemar uses discordant task pairs only.

## Limitations

- Mock providers only; no live adapter, retries, rate limiting or cost tracking.
- Checks are deterministic and label-oriented; free-form answer quality is out of scope.
- The example tasks and baseline are synthetic fixtures for demonstrating the mechanics, not a benchmark.

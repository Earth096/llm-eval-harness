# llm-eval-harness

LLM evaluation harness: blind model comparison, check-based scoring, failure taxonomy, paired statistics and a regression gate. Standard library only.

## Scope

Models are accessed through a small `Provider` protocol (a `name` and `generate(prompt) -> str`). Two kinds ship: deterministic mocks for offline runs, and an OpenAI-compatible chat-completions provider for real models, which also covers local servers such as Ollama, vLLM and LM Studio. Unknown model names are an error, not a silent fallback, so a typo cannot score as a perfect model.

The example data is synthetic and circular by construction: the prompts contain the label keywords the mock rules look for, so mock-a passes 16/16 and mock-b passes 12/16 by design. Those numbers demonstrate the harness (scoring, slices, statistics, gate), not model quality. The paired comparison of the two mocks gives McNemar p = 0.125, which the tool correctly reports as not enough evidence to call a winner on 16 tasks. No live-model numbers are claimed here; the provider is tested against a local scripted endpoint, not a real API.

## Features

- Blind comparison: the blind review sheet is a separate file with random ids, shuffled rows, and no model names, pass/fail or expected labels. The unblinding key is written to a third file, kept away from reviewers.
- Exact label parsing: output must contain one `label: <value>` line; mentioning the expected word elsewhere does not pass. Labels are case-normalised.
- Failure taxonomy: format, missing information, refusal, verbosity, wrong label. Deterministic checks cannot detect hallucination, so there is no hallucination category; that needs sampled human review.
- Per-check and per-label slices, Wilson 95% confidence intervals, exact McNemar test for paired comparison.
- Regression gate on pass-rate drops, new failure types, slice collapse and task-set changes. An empty baseline, a model missing from either side, or comparing a model with itself is an error rather than a vacuous pass.
- Run metadata: start time, task count, a SHA-256 fingerprint of the exact task set, and each provider's config identity (model, endpoint, temperature, seed). The gate refuses to compare runs over different task sets when both sides recorded a fingerprint.
- Latency per row and per model (mean, p95, max), measured for every provider. Token usage totals when the provider reports them; there is no pricing table, so no cost numbers go stale.
- Live provider with retries on 429, 5xx and connection errors, honouring `Retry-After`; other 4xx responses fail immediately. Malformed responses are errors, never scored as empty output. The API key is read from the environment at request time and never stored or written into run metadata.
- Single-file HTML report with escaped model output.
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

Against a real endpoint, `--models` lists the model ids to call. The key comes from `OPENAI_API_KEY` unless `--api-key-env` names another variable; leave it unset for local servers that need no key. Temperature defaults to 0, because an eval that samples differently every run cannot gate anything.

```bash
export OPENAI_API_KEY=...
llm-eval-harness run examples/tasks.jsonl \
  --provider openai-compatible --models model-a,model-b \
  --out results/live.json

# local server, no key
llm-eval-harness run examples/tasks.jsonl \
  --provider openai-compatible --models llama3.1 \
  --base-url http://localhost:11434/v1 --out results/local.json
```

`--base-url` also reads `LLM_EVAL_BASE_URL`. `--temperature`, `--max-tokens`, `--seed`, `--system-prompt` (empty string for none), `--timeout` and `--max-retries` tune the provider; whatever is set lands in the run metadata identity.

Without installing, from the repo root:

```bash
PYTHONPATH=src python -m llm_eval_harness run examples/tasks.jsonl --models mock-a,mock-b --out results/run.json
PYTHONPATH=src python -m pytest -q
```

## Custom providers

Anything with a `name` and `generate` works. Implement `generate_detailed` returning a `Generation` if the provider can also report token usage and finish reason; the runner records those when present.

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

Statistics use the standard library only. Wilson intervals handle small samples and rates near 0% or 100%. McNemar uses discordant task pairs only. Latency p95 is nearest-rank, so on 16 tasks it is the second slowest run, which is the honest reading of a tail that small.

## Limitations

- Checks are deterministic and label-oriented; free-form answer quality is out of scope.
- One completion per task: no repeated sampling, so pass@k and self-consistency are not measured. Temperature 0 narrows that gap, it does not close it.
- Token counts are reported, cost is not.
- The example tasks and baseline are synthetic fixtures for demonstrating the mechanics, not a benchmark.

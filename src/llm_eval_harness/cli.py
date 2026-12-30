"""Command line interface: run, compare, report, gate."""

import argparse
import json
import os
import sys
from typing import Any

from .models import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_SYSTEM_PROMPT,
    OpenAICompatibleProvider,
    ProviderError,
    register_provider,
)
from .report import render
from .runner import compare_models, gate, load_tasks, make_blind_view, run


def _write(path: str, text: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _load(path: str) -> dict[str, Any]:
    with open(path) as f:
        data: dict[str, Any] = json.load(f)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval-harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_parser = sub.add_parser("run", help="run tasks across models")
    run_parser.add_argument("tasks")
    run_parser.add_argument("--models", default="mock-a,mock-b")
    run_parser.add_argument(
        "--provider",
        choices=["mock", "openai-compatible"],
        default="mock",
        help="mock (default, offline) or a chat-completions endpoint; "
        "with openai-compatible, --models lists the model ids to call",
    )
    run_parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_EVAL_BASE_URL", DEFAULT_BASE_URL),
        help="chat-completions base URL (env: LLM_EVAL_BASE_URL)",
    )
    run_parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="environment variable holding the API key; "
        "leave it unset for local servers that need no key",
    )
    run_parser.add_argument("--temperature", type=float, default=0.0)
    run_parser.add_argument("--max-tokens", type=int, default=None)
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument(
        "--system-prompt",
        default=None,
        help="override the default system prompt; pass an empty string for none",
    )
    run_parser.add_argument("--timeout", type=float, default=60.0)
    run_parser.add_argument("--max-retries", type=int, default=3)
    run_parser.add_argument("--out", default="results/run.json")
    run_parser.add_argument(
        "--blind-out",
        default="results/blind.json",
        help="blind review sheet, written separately from the run",
    )
    run_parser.add_argument(
        "--blind-key-out",
        default="results/blind-key.json",
        help="unblinding key; keep this away from reviewers",
    )

    report_parser = sub.add_parser("report", help="render a run as one HTML file")
    report_parser.add_argument("run")
    report_parser.add_argument("--out", default="results/report.html")

    gate_parser = sub.add_parser("gate", help="fail if a run regressed against a baseline")
    gate_parser.add_argument("run")
    gate_parser.add_argument("--baseline", required=True)
    gate_parser.add_argument("--max-drop", type=float, default=0.05)
    gate_parser.add_argument(
        "--allow-new-failures",
        action="store_true",
        help="do not fail on failure types absent from the baseline",
    )

    compare_parser = sub.add_parser(
        "compare", help="paired comparison of two models in one run"
    )
    compare_parser.add_argument("run")
    compare_parser.add_argument("--a", required=True)
    compare_parser.add_argument("--b", required=True)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "run":
            model_names = [name.strip() for name in args.models.split(",") if name.strip()]
            if args.provider == "openai-compatible":
                if not model_names:
                    raise ValueError("no models named")
                for model_id in model_names:
                    register_provider(
                        OpenAICompatibleProvider(
                            model=model_id,
                            base_url=args.base_url,
                            api_key_env=args.api_key_env,
                            system_prompt=(
                                None
                                if args.system_prompt == ""
                                else args.system_prompt
                                if args.system_prompt is not None
                                else DEFAULT_SYSTEM_PROMPT
                            ),
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                            seed=args.seed,
                            timeout=args.timeout,
                            max_retries=args.max_retries,
                        )
                    )
            result = run(load_tasks(args.tasks), model_names)
            blind, key = make_blind_view(result["rows"])
            _write(args.out, json.dumps(result, indent=2))
            _write(args.blind_out, json.dumps(blind, indent=2))
            _write(args.blind_key_out, json.dumps(key, indent=2))
            print(json.dumps(result["summary"], indent=2))
            print(f"blind sheet: {args.blind_out} (key kept separate: {args.blind_key_out})")
        elif args.cmd == "report":
            _write(args.out, render(_load(args.run)))
            print(args.out)
        elif args.cmd == "gate":
            problems = gate(
                _load(args.run),
                _load(args.baseline),
                args.max_drop,
                allow_new_failures=args.allow_new_failures,
            )
            if problems:
                print("\n".join(problems))
                return 1
            print("gate passed")
        elif args.cmd == "compare":
            print(json.dumps(compare_models(_load(args.run), args.a, args.b), indent=2))
    except (ValueError, FileNotFoundError, json.JSONDecodeError, ProviderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

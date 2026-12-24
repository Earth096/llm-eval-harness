import argparse
import json
import os
import sys

from .report import render
from .runner import compare_models, gate, load_tasks, run


def _write(path, text):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _load(path):
    with open(path) as f:
        return json.load(f)


def main(argv=None):
    p = argparse.ArgumentParser(prog="prodevals")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run tasks across models")
    r.add_argument("tasks")
    r.add_argument("--models", default="mock-a,mock-b")
    r.add_argument("--out", default="results/run.json")

    rp = sub.add_parser("report", help="render a run as one HTML file")
    rp.add_argument("run")
    rp.add_argument("--out", default="results/report.html")

    g = sub.add_parser("gate", help="fail if a run regressed against a baseline")
    g.add_argument("run")
    g.add_argument("--baseline", required=True)
    g.add_argument("--max-drop", type=float, default=0.05)
    g.add_argument("--allow-new-failures", action="store_true",
                   help="do not fail on failure types absent from the baseline")

    c = sub.add_parser("compare", help="paired comparison of two models in one run")
    c.add_argument("run")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)

    a = p.parse_args(argv)
    if a.cmd == "run":
        result = run(load_tasks(a.tasks), a.models.split(","))
        _write(a.out, json.dumps(result, indent=2))
        print(json.dumps(result["summary"], indent=2))
    elif a.cmd == "report":
        _write(a.out, render(_load(a.run)))
        print(a.out)
    elif a.cmd == "gate":
        problems = gate(_load(a.run), _load(a.baseline), a.max_drop,
                        allow_new_failures=a.allow_new_failures)
        if problems:
            print("\n".join(problems))
            return 1
        print("gate passed")
    elif a.cmd == "compare":
        print(json.dumps(compare_models(_load(a.run), a.a, a.b), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

import argparse,json,sys
from .runner import load_tasks,run,gate
from .report import render

def main(argv=None):
    p=argparse.ArgumentParser(prog="prodevals")
    sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("run"); r.add_argument("tasks"); r.add_argument("--models",default="mock-a,mock-b"); r.add_argument("--out",default="results/run.json")
    rp=sub.add_parser("report"); rp.add_argument("run"); rp.add_argument("--out",default="results/report.html")
    g=sub.add_parser("gate"); g.add_argument("run"); g.add_argument("--baseline",required=True); g.add_argument("--max-drop",type=float,default=0.05)
    a=p.parse_args(argv)
    if a.cmd=="run":
        result=run(load_tasks(a.tasks),a.models.split(","))
        open(a.out,"w").write(json.dumps(result,indent=2))
        print(json.dumps(result["summary"],indent=2))
    elif a.cmd=="report":
        data=json.load(open(a.run)); open(a.out,"w").write(render(data)); print(a.out)
    elif a.cmd=="gate":
        problems=gate(json.load(open(a.run)),json.load(open(a.baseline)),a.max_drop)
        if problems:
            print("\n".join(problems)); return 1
        print("gate passed")
    return 0
if __name__=="__main__":
    sys.exit(main())

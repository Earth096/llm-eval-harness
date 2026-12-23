import json,random,hashlib
from collections import Counter
from .models import get_model
from .taxonomy import classify_failure

def load_tasks(path):
    tasks=[]
    with open(path) as f:
        for line in f:
            line=line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks

def score(task,output):
    checks=task.get("checks",["contains_label"])
    o=output.lower()
    results={}
    for c in checks:
        if c=="contains_label":
            results[c]=task.get("expected_label","") in o
        elif c=="has_format":
            results[c]="label:" in o
        elif c=="not_refusal":
            results[c]="cannot help" not in o
        elif c=="concise":
            results[c]=len(output.split())<=80
        else:
            results[c]=False
    return all(results.values()),results

def run(tasks,model_names,seed=7):
    rows=[]
    for name in model_names:
        model=get_model(name)
        for task in tasks:
            out=model.generate(task["prompt"])
            passed,checks=score(task,out)
            rows.append({"task_id":task["id"],"model":name,"prompt":task["prompt"],"output":out,"passed":passed,"checks":checks,"failure":classify_failure(task,out,passed)})
    # blind view: shuffled, anonymised
    blind=[{"task_id":r["task_id"],"output":r["output"],"passed":r["passed"],"failure":r["failure"],"blind_id":hashlib.sha256((r["model"]+r["task_id"]).encode()).hexdigest()[:8]} for r in rows]
    random.Random(seed).shuffle(blind)
    summary={}
    for name in model_names:
        mr=[r for r in rows if r["model"]==name]
        summary[name]={"total":len(mr),"passed":sum(r["passed"] for r in mr),"pass_rate":round(sum(r["passed"] for r in mr)/len(mr),4) if mr else 0,"failures":dict(Counter(r["failure"] for r in mr if r["failure"]))}
    return {"summary":summary,"rows":rows,"blind":blind}

def gate(current,baseline,max_drop=0.05):
    problems=[]
    for model,base in baseline.get("summary",{}).items():
        cur=current.get("summary",{}).get(model)
        if not cur:
            problems.append(f"{model}: missing in current run")
            continue
        drop=base["pass_rate"]-cur["pass_rate"]
        if drop>max_drop:
            problems.append(f"{model}: pass rate dropped {drop:.2%} ({base['pass_rate']:.2%} -> {cur['pass_rate']:.2%})")
    return problems

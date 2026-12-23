FAILURES=["format","missing_info","hallucination_risk","refusal","too_verbose","wrong_label"]
def classify_failure(task,output,passed):
    if passed:
        return None
    o=output.lower()
    if "cannot help" in o or "can't help" in o:
        return "refusal"
    if len(output.split())>80:
        return "too_verbose"
    if "label:" not in o:
        return "format"
    if task.get("expected_label") and task["expected_label"] not in o:
        return "wrong_label"
    return "missing_info"

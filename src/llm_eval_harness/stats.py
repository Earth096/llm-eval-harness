"""Small-sample statistics for eval results.

Eval sets are usually tiny compared with the claims people make from them.
4/4 passing is not "100% reliable", it is 4 observations. The helpers here
keep that honest:

- wilson_interval: confidence interval for a pass rate that behaves at
  small n and at rates near 0 or 1, where the normal approximation breaks.
- mcnemar_exact: paired comparison of two models on the same tasks. Only
  the tasks where the models disagree carry information, so the test runs
  on those discordant pairs, not on the two headline pass rates.
- tasks_for_margin: rough task count needed before a pass rate means much.

Standard library only, on purpose. Nothing here needs scipy.
"""

import math

Z_95 = 1.96


def wilson_interval(
    passed: int, total: int, z: float = Z_95
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns (low, high) in [0, 1]. With no tasks there is no information,
    so the interval is the whole range.
    """
    if total <= 0:
        return (0.0, 1.0)
    if not 0 <= passed <= total:
        raise ValueError("passed must be between 0 and total")
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value from discordant pair counts.

    a_only: tasks model A passed and model B failed.
    b_only: tasks model B passed and model A failed.

    Under the null (models equally good), each discordant task is a coin
    flip, so the count is binomial(n, 0.5). Exact, no chi-square
    approximation, which matters when discordant pairs are in single
    digits, which in evals is most of the time.
    """
    if a_only < 0 or b_only < 0:
        raise ValueError("discordant counts must be non-negative")
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2 * tail)


def tasks_for_margin(margin: float, rate: float = 0.5, z: float = Z_95) -> int:
    """Approximate tasks needed to estimate a pass rate within +/- margin.

    Normal approximation, worst case rate=0.5 by default. It is a planning
    number, not a guarantee: wanting +/-5% at 95% confidence means roughly
    385 tasks, which is why most 50-task evals cannot settle close calls.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    return math.ceil(z * z * rate * (1 - rate) / (margin * margin))

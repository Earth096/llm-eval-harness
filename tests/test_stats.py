import sys

sys.path.insert(0, "src")
from prodevals.stats import mcnemar_exact, tasks_for_margin, wilson_interval


def test_wilson_perfect_score_is_not_certainty():
    low, high = wilson_interval(4, 4)
    assert high == 1.0
    # 4/4 is compatible with a true rate barely above a coin flip.
    assert 0.50 < low < 0.55


def test_wilson_narrows_with_more_tasks():
    small = wilson_interval(8, 10)
    large = wilson_interval(800, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0])
    assert small[0] < 0.8 < small[1]


def test_wilson_zero_tasks_is_whole_range():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_rejects_impossible_counts():
    try:
        wilson_interval(5, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_mcnemar_no_discordant_pairs():
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_four_zero_is_not_significant():
    # The example run: 16/16 vs 12/16 looks decisive, paired it is not.
    assert abs(mcnemar_exact(4, 0) - 0.125) < 1e-9


def test_mcnemar_large_gap_is_significant():
    assert mcnemar_exact(20, 2) < 0.001
    assert mcnemar_exact(2, 20) < 0.001


def test_tasks_for_margin():
    assert tasks_for_margin(0.05) == 385
    assert tasks_for_margin(0.10) < tasks_for_margin(0.05)

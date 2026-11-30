"""Unit tests on a small hand-made example. Run: python -m pytest -q test_evaluation.py"""
import numpy as np
import pandas as pd
from evaluation import (pairwise_accuracy, brier_score, weighted_mae, join_scores,
                        bootstrap_ci, accuracy_ci, paired_bootstrap_diff)

# 3 headlines x, y, z; scores: x=2, y=1, z=0
SC = pd.DataFrame({"arm_id": ["x", "y", "z"], "score": [2.0, 1.0, 0.0]})
PAIRS = pd.DataFrame({
    "arm_id_a": ["x", "y", "z", "x"], "arm_id_b": ["y", "z", "x", "z"],
    "a_wins":   [1,   0,   0,   0],   # pair 2: y loses to z -> model is wrong
    "tie":      [False, False, False, True],   # the last one is excluded
    "clear_gap": [True, False, True, False],
    "story_cluster": ["s1", "s1", "s2", "s2"]})


def test_join():
    j = join_scores(PAIRS, SC)
    assert list(j.score_diff) == [1.0, 1.0, -2.0, 2.0]


def test_pairwise_accuracy():
    acc = pairwise_accuracy(PAIRS, SC)
    # excluding ties: pair1 right, pair2 wrong, pair3 right -> 2/3; clear_gap: pairs 1 and 3 -> 1
    assert np.isclose(acc["all"], 2 / 3) and np.isclose(acc["clear_gap"], 1.0)


def test_equal_scores_count_half():
    acc = pairwise_accuracy(PAIRS, pd.DataFrame({"arm_id": ["x", "y", "z"], "score": [0, 0, 0]}))
    assert np.isclose(acc["all"], 0.5)


def test_brier():
    assert np.isclose(brier_score([1, 0, 0.5], [1, 0, 1]), 0.25 / 3)


def test_mae():
    r = weighted_mae([1, -1], [0.5, -1], [1, 3])
    assert np.isclose(r["mae"], 0.5 / 4) and np.isclose(r["mae_zero"], 1.0)


def test_bootstrap_and_fast_ci_agree():
    j = join_scores(PAIRS, SC)
    v, lo, hi = bootstrap_ci(lambda p: pairwise_accuracy(p)["all"], j, n=200)
    fast = accuracy_ci(j, n=200)
    assert np.isclose(v, fast["all"][0]) and lo <= v <= hi


def test_paired_diff_self_is_zero():
    j = join_scores(PAIRS, SC)
    r = paired_bootstrap_diff(j, j, n=100)
    assert r["diff"] == 0 and not r["significant"]

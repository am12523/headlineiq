from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd


ACTIONS = ("publish", "short_test", "full_test")
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.01)


@dataclass(frozen=True)
class Scenario:
    name: str = "main"
    traffic: int = 10_000
    short: int = 1_000
    full: int = 4_000
    gap_scale: float = 1.0
    confidence_scale: float = 1.0


def weights_for(data):
    pairs_per_group = data.groupby("group_id")["group_id"].transform("size")
    return 1 / pairs_per_group.to_numpy()


def choices(prob, thresholds):
    low, high = thresholds
    confidence = np.maximum(prob, 1 - prob)
    return np.where(
        confidence >= high,
        0,
        np.where(confidence >= low, 1, 2),
    )


def replay(data, models, scenario, seed, draws=512):
    if not 0 < scenario.short < scenario.full < scenario.traffic:
        raise ValueError("Expected 0 < short < full < total impressions.")
    if scenario.short % 2 or scenario.full % 2:
        raise ValueError("Test sizes must be even for a 50/50 split.")

    rates = data[["ctr_a", "ctr_b"]].to_numpy()
    middle = rates.mean(axis=1, keepdims=True)
    a, b = np.clip(middle + scenario.gap_scale * (rates - middle), 0, 1).T
    best = np.maximum(a, b)
    rng = np.random.default_rng(seed)
    test_clicks, test_hits = [], []

    for size in (scenario.short, scenario.full):
        # I count the test impressions as part of the total traffic budget.
        clicks_a = rng.binomial(size // 2, a, size=(draws, len(a)))
        clicks_b = rng.binomial(size // 2, b, size=(draws, len(b)))

        # If the test is tied, I give each title a 50% chance of being picked.
        chance_a = (
            (clicks_a > clicks_b) + 0.5 * (clicks_a == clicks_b)
        ).mean(axis=0)
        rollout_ctr = chance_a * a + (1 - chance_a) * b
        pilot_clicks = size * (a + b) / 2

        test_clicks.append(pilot_clicks + (scenario.traffic - size) * rollout_ctr)
        test_hits.append(chance_a * (a == best) + (1 - chance_a) * (b == best))

    output = {}
    for model in models:
        prob = 0.5 + scenario.confidence_scale * (data[model].to_numpy() - 0.5)
        chance_a = (prob > 0.5) + 0.5 * (prob == 0.5)
        direct_ctr = chance_a * a + (1 - chance_a) * b
        clicks = np.column_stack((scenario.traffic * direct_ctr, *test_clicks))
        hits = np.column_stack((
            chance_a * (a == best) + (1 - chance_a) * (b == best),
            *test_hits,
        ))
        output[model] = (prob, clicks, hits)

    return output, scenario.traffic * best


def fit_rule(prob, clicks, weights):
    rows = np.arange(len(prob))
    candidates = []

    for low, high in combinations_with_replacement(THRESHOLDS, 2):
        action = choices(prob, (low, high))
        counts = np.bincount(action, minlength=len(ACTIONS))

        # I only compare rules that use all three actions on the tuning data.
        if (counts == 0).any():
            continue

        candidates.append({
            "short_from": low,
            "publish_from": high,
            "mean_clicks": np.average(clicks[rows, action], weights=weights),
            "publish_share": np.average(action == 0, weights=weights),
            "short_test_share": np.average(action == 1, weights=weights),
            "full_test_share": np.average(action == 2, weights=weights),
        })

    if not candidates:
        raise ValueError(
            "No threshold pair in THRESHOLDS uses all three actions "
            "on the tuning data."
        )

    grid = pd.DataFrame(candidates).sort_values(
        ["mean_clicks", "publish_share", "full_test_share"],
        ascending=[False, False, True],
        kind="stable",
    )
    picked = grid.iloc[0]
    return (picked["short_from"], picked["publish_from"]), grid


def summarize(action, clicks, hits, oracle, weights, scenario):
    rows = np.arange(len(action))
    chosen_clicks = clicks[rows, action]
    average = np.average(chosen_clicks, weights=weights)
    test_impressions = np.array([0, scenario.short, scenario.full])[action]

    summary = {
        "mean_clicks": average,
        "clicks_per_1000": 1000 * average / scenario.traffic,
        "click_regret": np.average(oracle - chosen_clicks, weights=weights),
        "best_headline_rate": np.average(hits[rows, action], weights=weights),
        "mean_test_impressions": np.average(test_impressions, weights=weights),
    }
    summary.update({
        f"{name}_share": np.average(action == i, weights=weights)
        for i, name in enumerate(ACTIONS)
    })
    return summary
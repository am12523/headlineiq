"""95% uncertainty intervals for the decision-analysis click differences.

Run from the repo root (after run_analysis.py, same settings):
    python decision_analysis/uncertainty.py
    python decision_analysis/uncertainty.py --test        # official test split, once at the end

It rebuilds exactly what run_analysis.py evaluates (same seeds, draws, tuning/reserved
stories and fitted 55%/70% rules), then bootstraps over STORIES: whole stories are
resampled with replacement, because pairs from the same story are not independent.
The point estimates therefore match comparisons.csv / policy_results.csv.

Output: decision_analysis/outputs/<validation_holdout|official_test>/uncertainty.csv
Differences are in clicks per 1,000 impressions (positive = the first policy is better).
"""

import argparse

import numpy as np
import pandas as pd

from inputs import ROOT, load_data, split_validation
from policy import choices, fit_rule, replay, weights_for
from run_analysis import SCENARIOS, SEED

BOOTSTRAP_SEED = 2026
PUBLISH, SHORT, LONGER = 0, 1, 2


def per_pair_clicks(replayed, model, rule):
    """Clicks per 1,000 impressions for each pair under each policy (rule + three fixed ones)."""
    prob, clicks, _ = replayed[model]
    rows = np.arange(len(prob))
    return {
        "rule": clicks[rows, choices(prob, rule)],
        "always_publish": clicks[:, PUBLISH],
        "always_short_test": clicks[:, SHORT],
        "always_longer_test": clicks[:, LONGER],
    }


def bootstrap_ci(diff, weights, stories, n_boot, seed):
    """Weighted mean difference + 95% CI, resampling whole stories (Poisson bootstrap)."""
    _, story_index = np.unique(stories, return_inverse=True)
    rng = np.random.default_rng(seed)
    story_weights = rng.poisson(1.0, size=(n_boot, story_index.max() + 1))
    w = story_weights[:, story_index] * weights          # pair weight x story draw
    boot = (w @ diff) / w.sum(axis=1)
    estimate = np.average(diff, weights=weights)
    low, high = np.percentile(boot, [2.5, 97.5])
    return estimate, low, high


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", default="distilbert")
    parser.add_argument("--second", default="tfidf_ridge")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    models = (args.primary, args.second)

    # same tuning as run_analysis.py
    tune, holdout = split_validation(load_data(models, "val"), SEED)
    training, _ = replay(tune, models, SCENARIOS[0], SEED + 1, args.draws)
    tune_weights = weights_for(tune)
    rules = {m: fit_rule(training[m][0], training[m][1], tune_weights)[0] for m in models}
    if args.test:
        holdout = load_data(models, "test")
    weights = weights_for(holdout)
    stories = holdout["story_cluster"].values

    rows = []
    for scenario in SCENARIOS:
        replayed, _ = replay(holdout, models, scenario, SEED + 2, args.draws)
        scale = 1000 / scenario.traffic
        first = {k: v * scale for k, v in per_pair_clicks(replayed, models[0], rules[models[0]]).items()}
        second = {k: v * scale for k, v in per_pair_clicks(replayed, models[1], rules[models[1]]).items()}
        comparisons = {
            f"{models[0]} rule vs always publish": first["rule"] - first["always_publish"],
            f"{models[0]} rule vs always short test": first["rule"] - first["always_short_test"],
            f"{models[0]} rule vs always longer test": first["rule"] - first["always_longer_test"],
            f"{models[0]} rule vs {models[1]} rule": first["rule"] - second["rule"],
        }
        for name, diff in comparisons.items():
            est, low, high = bootstrap_ci(diff, weights, stories, args.bootstrap, BOOTSTRAP_SEED)
            rows.append({"scenario": scenario.name, "comparison": name,
                         "diff_clicks_per_1000": est, "ci_low": low, "ci_high": high,
                         "excludes_zero": bool(low > 0 or high < 0)})

    out = pd.DataFrame(rows)
    folder = ROOT / "decision_analysis" / "outputs" / ("official_test" if args.test else "validation_holdout")
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / "uncertainty.csv", index=False)

    shown = out.assign(**{c: out[c].round(3) for c in ["diff_clicks_per_1000", "ci_low", "ci_high"]})
    print(shown.to_string(index=False))
    print(f"\nsaved {folder / 'uncertainty.csv'}  ({len(np.unique(stories))} stories, "
          f"{args.bootstrap} bootstrap draws)")


if __name__ == "__main__":
    main()

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd

from inputs import ROOT, load_data, split_validation
from policy import ACTIONS, Scenario, choices, fit_rule, replay, summarize, weights_for

SEED = 242
SCENARIOS = (
    Scenario(),
    Scenario("low_traffic", 2_000, 200, 800),
    Scenario("high_traffic", 20_000, 2_000, 8_000),
    Scenario("smaller_pilots", short=500, full=2_000),
    Scenario("larger_pilots", short=2_000, full=6_000),
    Scenario("smaller_ctr_gaps", gap_scale=0.5),
    Scenario("larger_ctr_gaps", gap_scale=1.5),
    Scenario("lower_confidence", confidence_scale=0.75),
)


def evaluate(data, models, rules, scenarios, draws):
    weights = weights_for(data)
    summary, comparisons = [], []

    for scenario in scenarios:
        replayed, oracle = replay(data, models, scenario, SEED + 2, draws)
        picked_actions, picked_titles, policy_clicks = {}, {}, {}

        for model in models:
            prob, clicks, hits = replayed[model]
            action = choices(prob, rules[model])
            picked_actions[model] = action
            picked_titles[model] = np.sign(prob - 0.5)

            chosen = summarize(action, clicks, hits, oracle, weights, scenario)
            publish = summarize(
                np.zeros(len(data), dtype=int), clicks, hits, oracle, weights, scenario,
            )
            policy_clicks[model] = chosen["clicks_per_1000"]

            for i, fixed in enumerate(ACTIONS):
                fixed_summary = summarize(
                    np.full(len(data), i), clicks, hits, oracle, weights, scenario,
                )
                summary.append(dict(
                    scenario=scenario.name,
                    model=model,
                    policy=f"always_{fixed}",
                    **fixed_summary,
                ))
            summary.append(dict(
                scenario=scenario.name, model=model, policy="tuned_rule", **chosen,
            ))

            if model == models[0]:
                comparisons.append({
                    "scenario": scenario.name,
                    "comparison": "tuned_rule_minus_always_publish",
                    "first": model,
                    "second": model,
                    "action_change_share": np.average(action != 0, weights=weights),
                    "clicks_per_1000_difference":
                        chosen["clicks_per_1000"] - publish["clicks_per_1000"],
                })

        first, second = models
        both_publish = (picked_actions[first] == 0) & (picked_actions[second] == 0)
        comparisons.append({
            "scenario": scenario.name,
            "comparison": "first_model_minus_second_model",
            "first": first,
            "second": second,
            "action_change_share": np.average(
                picked_actions[first] != picked_actions[second], weights=weights,
            ),
            "both_publish_different_pick_share": np.average(
                both_publish & (picked_titles[first] != picked_titles[second]),
                weights=weights,
            ),
            "clicks_per_1000_difference": policy_clicks[first] - policy_clicks[second],
        })

    return pd.DataFrame(summary), pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", default="distilbert")
    parser.add_argument("--second", default="tfidf_ridge")
    parser.add_argument(
        "--test", action="store_true",
        help="Evaluate the validation-tuned rules on the official test split.",
    )
    parser.add_argument("--draws", type=int, default=512)
    args = parser.parse_args()
    models = (args.primary, args.second)
    if models[0] == models[1] or args.draws < 1:
        parser.error("Choose two different models and a positive number of draws.")

    tune, holdout = split_validation(load_data(models, "val"), SEED)
    training, _ = replay(tune, models, SCENARIOS[0], SEED + 1, args.draws)
    rules, grids = {}, []
    weights = weights_for(tune)

    for model in models:
        prob, clicks, _ = training[model]
        rules[model], grid = fit_rule(prob, clicks, weights)
        grids.append(grid.assign(model=model))

    if args.test:
        holdout = load_data(models, "test")

    label = "official_test" if args.test else "validation_holdout"
    output = ROOT / "decision_analysis" / "outputs" / label
    output.mkdir(parents=True, exist_ok=True)

    summary, comparisons = evaluate(holdout, models, rules, SCENARIOS, args.draws)
    summary.to_csv(output / "policy_results.csv", index=False)
    comparisons.to_csv(output / "comparisons.csv", index=False)
    pd.concat(grids, ignore_index=True).to_csv(output / "threshold_search.csv", index=False)
    pd.DataFrame([
        {"model": model, "short_from": low, "publish_from": high}
        for model, (low, high) in rules.items()
    ]).to_csv(output / "chosen_rules.csv", index=False)
    pd.DataFrame(map(asdict, SCENARIOS)).to_csv(output / "scenarios.csv", index=False)

    print(f"Evaluation: {label} | tuning pairs: {len(tune):,} | evaluation pairs: {len(holdout):,}")
    print(comparisons.query("scenario == 'main'").round(4).to_string(index=False))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
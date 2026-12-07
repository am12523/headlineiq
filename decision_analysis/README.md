# HeadlineIQ Decision Analysis

Given two candidate headlines for the same story, should an editor publish
the model’s preferred headline, run a short A/B test, or run a longer test?
We simulate all three actions under a fixed traffic budget and count clicks
from both the testing and publication stages.

## What the analysis covers

1. **Choose a decision rule with DistilBERT.** We use part of the validation
   data to find two confidence thresholds, then evaluate the rule on reserved
   stories. In the main scenario, the selected rule runs a longer test below
   55% confidence, a short test from 55% to below 70%, and publishes immediately
   at 70% or higher.
2. **Compare the rule with always publishing.** Both policies use DistilBERT.
   This comparison measures what the editor gains by deciding when to test.
   In the main simulation, the rule gained about 0.237 clicks per 1,000
   impressions and used an average of 1,623 of the 10,000 impressions for
   testing. We also vary total traffic, test size, and the gap between headline
   click rates to see when the result changes.
3. **Compare DistilBERT with TF-IDF Ridge.** We tune each model’s thresholds
   separately and evaluate both on the same stories. Both models chose 55%
   and 70%, but their confidence scores led to different actions for about
   49.8% of pairs. The estimated click difference was small: 0.070 clicks
   per 1,000 impressions in favor of DistilBERT in the main simulation.

## Python files

| File | What it does |
| --- | --- |
| `inputs.py` | Joins model predictions to historical headline pairs and splits validation data by story into tuning and evaluation sets. |
| `policy.py` | Simulates the three actions, searches for thresholds that use all three, and calculates clicks, test traffic, and how often the better headline was selected. |
| `run_analysis.py` | Runs all three parts, repeats the comparisons under different scenarios, and saves the results. |

## How to run

From the `headlineiq` repository root:

```bash
python -m pip install numpy pandas joblib scikit-learn
python3 decision_analysis/run_analysis.py
```

Run `run_analysis.py` only. It calls the other two files automatically.
The default run reads `data/cleaned/pairs.csv`,
`results/pwin_distilbert.csv`, and `results/pwin_tfidf_ridge.csv`.

## Outputs

The default run writes these files to `decision_analysis/outputs/validation_holdout/`:

| File | What to look for |
| --- | --- |
| `chosen_rules.csv` | The two selected thresholds for each model. |
| `threshold_search.csv` | The candidate threshold pairs, expected clicks, and action shares on the tuning data. |
| `policy_results.csv` | Clicks, testing traffic, and headline selection results for each policy and scenario. |
| `comparisons.csv` | The rule versus always publishing, and DistilBERT versus TF-IDF Ridge. |
| `scenarios.csv` | The traffic budgets, test sizes, and other assumptions used in each scenario. |

Start with `chosen_rules.csv`, then look at the `main` rows in
`policy_results.csv` and `comparisons.csv`.

### Official test split

Once per-pair test probabilities or per-headline test scores for both models
are available in `results/`, run:

```bash
python decision_analysis/run_analysis.py --test
```

This evaluates the validation-tuned rules on the official test split and
writes the same files to `decision_analysis/outputs/official_test/`.
The figures above come from simulations on reserved validation stories.

## AI use

Codex was used to assist with code generation.
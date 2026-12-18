# HeadlineIQ

IEOR 242A Fall 2026 - Group 19
Caoheng Gu, Yuhao Zhang, Ananya Mittal, Fleurine Jaegler, Siyu Peng

Editors often write a few headlines for the same story and have to decide which one to run. Our project does two things:

1. **Predict which headline gets more clicks**, using the Upworthy Research Archive (every headline A/B test Upworthy ran from 2013 to 2015).
2. **Decide what to do with that prediction**: publish the top headline right away, run a short A/B test, or run a longer one. The answer depends on how confident the model is.

**Live app:** https://headlineiq-242a.streamlit.app/ (it sleeps if nobody has opened it for a while; click "wake up" and give it a minute)

## Main results

- DistilBERT is our best model: it picks the headline with more clicks in **63.6%** of validation pairs (**76.8%** when the gap is clear). TF-IDF + Ridge is close behind and much cheaper (60.7% / 71.4%). Because the click counts are noisy, even a perfect model would top out around 81%.
- Our confidence rule: run a longer test below 55% confidence, a short test from 55% to 70%, and publish at 70% or higher. In the simulation it beats always publishing by 0.237 clicks per 1,000 impressions (95% CI 0.157 to 0.318) and always running a short test by 0.083 (95% CI 0.051 to 0.113).
- Testing stops paying off when traffic is low or the two headlines are nearly the same.

## What's in here

```
data/raw/              original Upworthy csvs (exploratory, confirmatory, holdout)
data/cleaned/          cleaned tables made by clean_data.py
clean_data.py          cleans the raw data and makes the train/val/calib/test split
eda.ipynb              EDA + a check on whether results hold over time
CLEANING.md            how the cleaning was done + what the columns mean
FINDINGS.md            main takeaways from the EDA

src/                   features, the four models, calibration, evaluation, predict()
  augmentation_check.py   extra experiment: does text augmentation help? (it doesn't)
  noise_check.py          extra experiment: does shrinking noisy click rates help?
models/                saved models and calibrators (see models/README.md)
results/               model scores, win probabilities, val/test accuracy, extra experiments
figures/               calibration and model comparison plots
colab/                 how we trained DistilBERT on a Colab GPU

decision_analysis/     publish vs short test vs longer test simulation (see its README)
prototype/             Streamlit app (see its README)
```

## How to run

We used Python 3.12. From the repo root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Everything (cleaned data, saved models, scores, outputs) is already in the repo, so each step can be run on its own:

| Step | Command | What it does |
| --- | --- | --- |
| 1. Clean the data | `python clean_data.py` | Remakes `data/cleaned/` from `data/raw/` (about a minute) |
| 2. EDA | `jupyter notebook eda.ipynb` | Plots and the time-generalization check |
| 3. Models | `python src/model_logreg.py`, `python src/model_tfidf_ridge.py`, `python src/model_catboost.py` | Retrains a model and writes its scores to `results/` |
| 4. Calibrate + compare | `python src/evaluate.py --all` | Calibrates each model and writes `results/comparison_val.csv` |
| 5. Decision analysis | `python decision_analysis/run_analysis.py` then `python decision_analysis/uncertainty.py` | Simulates the three actions and adds 95% CIs |
| 6. App | `cd prototype && streamlit run app.py` | Opens the app at http://localhost:8501 |
| Extra checks | `python src/augmentation_check.py`, `python src/noise_check.py` | Augmentation and noise-reduction experiments |
| App tests | `cd prototype && python -m pytest tests/` | Checks the app and decision rule (31 tests) |

**DistilBERT:** the trained weights (`models/distilbert.pt`) are too big for GitHub, so they aren't in the repo. We trained it on a free Colab GPU (`colab/distilbert_colab.md`, about 5 minutes) and saved its scores in `results/`, so the decision analysis and the app work without the weights.

To predict for your own headlines:

```python
from src.predict import predict
out = predict(["Headline one", "Headline two"], model="tfidf_ridge")
out["ranking"], out["p_top1_vs_top2"]
```

## Data and split

Each file in `data/cleaned/` has a `split` column (`train` / `val` / `calib` / `test`, 60/15/10/15). We split by story instead of using the archive's own holdout file as the test set. Upworthy retested the same stories a lot, and 94% of the holdout tests share a story with the other files, so the test score would have been inflated. We also dropped the 2013-14 period where the archive says randomization was broken. Details are in CLEANING.md.

- `headline_arms.csv`: one row per headline (target `logit_vs_group`, weights `impressions`)
- `pairs.csv`: pairs of headlines from the same test, for pairwise accuracy, calibration and the decision simulation
- `packages_clean.csv`: the cleaned data at the original level (one row per package)

## Data source

Matias, J. N., Munger, K., Aubin Le Quere, M., & Ebersole, C. (2021). The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media. *Scientific Data*, 8, 195. https://doi.org/10.1038/s41597-021-00934-7

Data from https://osf.io/jd64p/ (CC BY 4.0).

## AI use

We used AI assistants (Claude and Codex) to help write code across the project (cleaning, EDA, models, decision analysis, the app and the extra checks) and to help draft documentation, slides and the report. We checked the outputs ourselves: the raw counts match the paper, the results were reproduced by rerunning the scripts, and we reviewed the analysis choices as a team.

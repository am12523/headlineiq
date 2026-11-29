# HeadlineIQ

IEOR 242A Fall 2026 - Group 19
Caoheng Gu, Yuhao Zhang, Ananya Mittal, Fleurine Jaegler, Siyu Peng

Our project is about helping editors pick headlines. We predict which headline will get more clicks and then look at when it's worth running an A/B test vs just publishing the top-ranked headline. We're using the Upworthy Research Archive, which has every headline A/B test Upworthy ran from 2013 to 2015 (about 32k tests).

## What's in here

```
data/raw/        original Upworthy csvs (exploratory, confirmatory, holdout)
data/cleaned/    cleaned tables made by clean_data.py
clean_data.py    cleans the raw data and makes the train/val/calib/test split
eda.ipynb        EDA + a check on whether results hold over time
CLEANING.md      how the cleaning was done + what the columns mean
FINDINGS.md      main takeaways from the EDA
```

## How to run

Python 3.10+. Install the packages:

```
pip install pandas numpy scipy scikit-learn matplotlib vaderSentiment jupyter
```

Then:

```
python clean_data.py      # remakes data/cleaned/ from data/raw/ (takes about a minute)
jupyter notebook eda.ipynb
```

The cleaned files are already in the repo, so you only need to run `clean_data.py` if you change something in it.

## Which file to use

- `data/cleaned/headline_arms.csv` - one row per headline. Use this for models that predict CTR for each headline. `logit_vs_group` is probably a better target than raw `ctr` (see FINDINGS.md), and `impressions` can be used as weights.
- `data/cleaned/pairs.csv` - pairs of headlines from the same test. Use this for pairwise accuracy, calibration and the decision simulation.
- `data/cleaned/packages_clean.csv` - the cleaned data at the original level (one row per package), in case you need it.

Every file has a `split` column (`train` / `val` / `calib` / `test`). Please don't use `test` until the final evaluation.

Heads up: we split by story instead of using the archive's own holdout file as the test set. Upworthy retested the same stories a lot, and 94% of the holdout tests share a story with the other files, so the test score would have been inflated. Details are in CLEANING.md.

## Data source

Matias, J. N., Munger, K., Aubin Le Quere, M., & Ebersole, C. (2021). The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media. *Scientific Data*, 8, 195. https://doi.org/10.1038/s41597-021-00934-7

Data from https://osf.io/jd64p/ (CC BY 4.0).

## AI use

We used Claude (Anthropic) to help write the cleaning script and the EDA notebook code. We checked the outputs against the archive documentation (the raw counts match the paper) and reviewed the results ourselves.

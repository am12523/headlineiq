# EDA findings

From `eda.ipynb`. Everything here uses train/val/calib only; we didn't look at test results.

## 1. Data

- Raw data matches the archive paper exactly (32,487 tests, 150,817 packages, 538M impressions).
- We dropped 7,019 tests (22%) because of the randomization bug the archive authors found.
- Upworthy retested the same stories a lot (25,468 tests but only 6,096 stories), and 94% of the archive's holdout tests share a story with the other files. That's why we split by story (see CLEANING.md).

## 2. The story matters way more than the headline

- About **82%** of the variation in CTR is between groups (the story + image), not between headlines.
- So predicting raw CTR from the headline alone will look bad no matter what model we use. We think it makes more sense to:
  - predict CTR relative to the group (`logit_vs_group`), and
  - use **pairwise accuracy** (did we pick the better headline?) as the main metric.
- Headlines still matter within a story though: the best headline in a group gets about **1.94x** the clicks of the worst (median), and in 74% of groups the best is at least 1.5x the worst.
- CTR dropped a lot over time (about 1.7% in 2013 to about 0.9% in 2015), which is another reason not to rely on raw CTR.

## 3. The labels are noisy

- A typical headline got around **3,100 impressions** (about 30 clicks), and only **29% of pairs** have a statistically clear winner.
- We estimated a "noise ceiling": even a model that knew every headline's true CTR would only match the observed winner about **81%** of the time (about **98%** on clear-gap pairs). We checked this estimate with simulated data and it matched.
- So something like 60-65% pairwise accuracy is actually a reasonable result. We should show the ceiling next to our model results.

## 4. What kinds of headlines win (train data)

Looking at pairs where only one headline has the feature, how often does that one win:

| feature | wins | pairs |
|---|---|---|
| has a number | 55.8% | 13,433 |
| starts with a number | 55.1% | 3,801 |
| "this / these / here's" | 54.8% | 27,247 |
| all caps word | 46.3% | 5,017 |
| quote | 47.9% | 7,893 |
| colon | 43.5% | 4,638 |
| question | 42.3% | 16,369 |
| exclamation mark | 41.9% | 2,425 |

- No real difference for "you/your", "I/we", negation or "curiosity" phrases.
- Really short headlines (6 words or less) do worse; after about 10 words it levels off.
- Headlines that name the cause directly ("water", "equality", "rights", "health") lose to other headlines for the same story, while story/emotional words ("saw", "asked", "angry", "sad", "realize") win.
- Caveat: we tested 12 features without correcting for multiple comparisons, and features can overlap.

## 5. Quick baselines + does it work in 2015?

We trained quick (untuned) pairwise models on 2013-14 train stories and tested them on unseen 2013-14 stories and on 2015 stories:

| model | 2013-14 unseen stories | 2015 unseen stories |
|---|---|---|
| simple rule (numbers/"this" good, questions/"!" bad) | 54.2% / 58.1% | 53.0% / 56.5% |
| logistic regression, headline features | 55.1% / 60.6% | 55.2% / 60.7% |
| logistic regression, TF-IDF + features | 60.6% / 70.9% | 59.6% / 69.6% |
| noise ceiling | 81.7% / 98.1% | 78.0% / 96.4% |

(all pairs / clear-gap pairs)

- TF-IDF clearly beats the simpler models, so words carry information our hand-made features miss.
- Results barely drop in 2015 (about 1 point at most), even though CTR had halved by then. So the patterns seem to hold over time.
- We still can't say anything about other publishers, so that stays a limitation.

## 6. Numbers for the decision simulation

- Traffic per headline: about 3,100 impressions (2,100-5,400 for most tests)
- Headlines per test: usually 4 (2-6 is common)
- Spread of true headline effects: about 0.30 on the log-odds scale (roughly +/-35% CTR)
- Only ~29% of pairs can be told apart at normal traffic, so short tests often won't find the better headline. That's where a model's prediction should help the most.

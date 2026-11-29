# Data cleaning

All of this is in `clean_data.py`. Running it takes the 3 raw files in `data/raw/` and makes the 3 files in `data/cleaned/`.

## Raw data

We used the three package files from the Upworthy Research Archive (https://osf.io/jd64p/):

| file | packages | tests |
|---|---|---|
| exploratory | 22,666 | 4,873 |
| confirmatory | 105,551 | 22,743 |
| holdout | 22,600 | 4,871 |
| **total** | **150,817** | **32,487** |

These match the numbers in the archive paper, and the total impressions (538,272,878) match too. A "package" is one headline + image version in a test, and readers were randomly assigned to the packages in each test.

## Steps

**1. Text cleanup.** For headlines (and the excerpt/lede, which we only use for step 5):
- removed HTML tags (208 headlines had things like `<br>`, `<strong>`, `<span>` in them)
- fixed HTML codes like `&amp;`
- changed curly quotes and long dashes to normal ones
- removed extra spaces

We didn't lowercase because ALL CAPS words might matter for clicks.

**2. Dropped invalid rows.** Rows with no test id, an empty headline, no date, 0 impressions, or more clicks than impressions. Only 1 row was dropped (empty headline).

**3. Dropped exact duplicates.** There weren't any.

**4. Dropped tests from the randomization bug period.** In 2024 the archive authors found that tests run between **June 25, 2013 and January 10, 2014** had randomization problems, and they recommend not using them. Our version of the files doesn't have their `problem` column, so we dropped by date instead. This removed **7,019 tests (28,440 packages)**, which is about 22% of the data.

**5. Dropped tests with fewer than 2 packages.** None after the steps above.

That leaves **122,376 packages in 25,468 tests** (`packages_clean.csv`).

## Headline arms (`headline_arms.csv`)

The archive docs say readers only saw the **headline and the image** (excerpt, lede and share text weren't shown). So to compare headlines fairly, we only compare headlines that are in the same test **and** use the same image. We call that a comparison group.

- If the exact same headline + image shows up more than once in a test, we added their impressions and clicks together (1,735 packages got merged this way).
- We kept groups with at least 2 different headlines. That gives **14,128 groups and 61,747 headlines**.
- A lot of tests were image tests (same headline, different images). Those don't help us compare headlines, so they drop out here.

## Pairs (`pairs.csv`)

Every pair of headlines in the same group (117,495 pairs). We randomly decided which headline is A and which is B, so A wins about half the time. `clear_gap` marks pairs where a two-proportion z-test says the difference is significant (p < 0.05). There are 52 pairs where both headlines had exactly the same CTR (`tie`), which should be dropped when computing accuracy.

## Train / val / calib / test split

Our proposal said we'd use the archive's holdout file as the test set. When we looked at the data, though, we found Upworthy **retested the same stories a lot**: the 25,468 tests are really only about **6,096 stories** (median 4 tests per story, one story was tested 50 times). The archive split its files by test, not by story, so **94% of the holdout tests (3,596 of 3,812) are about a story that's also in the other two files**. A model could do well on that holdout just by recognizing stories it has already seen.

So we split by story instead:
- Two tests count as the same story if they share an identical headline (ignoring case and punctuation) or the same lede (only ledes 60+ characters long, since short ones are too generic).
- Each whole story goes into one split: **60% train, 15% val, 10% calib, 15% test** (by number of tests). We did this month by month so each split covers the whole time range. Random seed 242.
- No story is in more than one split.

| split | tests | headlines | pairs | what it's for |
|---|---|---|---|---|
| train | 15,272 | 37,030 | 70,539 | fitting models |
| val | 3,828 | 9,328 | 17,861 | comparing/tuning models |
| calib | 2,557 | 6,087 | 11,165 | turning predicted CTR differences into win probabilities |
| test | 3,811 | 9,302 | 17,930 | final evaluation only |

## Columns

**headline_arms.csv**

| column | meaning |
|---|---|
| `arm_id`, `group_id` | ids for the headline and its comparison group (test + image) |
| `clickability_test_id` | Upworthy's test id |
| `story_cluster` | story id from the split step |
| `split` | train / val / calib / test |
| `source_part` | which raw file it came from |
| `created_at`, `test_week` | when the test ran |
| `headline` | cleaned headline |
| `impressions`, `clicks`, `ctr` | results for this headline (ctr = clicks / impressions) |
| `group_ctr` | CTR of the whole group |
| `ctr_rel` | ctr / group_ctr (1 = average for its group) |
| `logit_vs_group` | log-odds of this headline minus the group's (smoothed) |
| `rank_in_group` | 1 = best CTR in its group |
| `n_headlines_in_group`, `n_packages_merged` | group size, and how many packages were merged into this row |
| `winner` | whether Upworthy's editors picked it after the test (not the same as best CTR) |
| `n_chars` ... `sentiment_neg` | text features: length, numbers, question/exclamation marks, colons, quotes, all caps words, you/I words, "this/these", curiosity phrases, negation, title case, VADER sentiment |

**pairs.csv** has `_a` and `_b` versions of the headline, impressions, clicks and CTR, plus `ctr_diff` (A minus B), `a_wins`, `tie`, `p_value` and `clear_gap`.

**packages_clean.csv** is the cleaned original data plus `story_cluster` and `split`. Note that `significance` and `first_place` are not real statistical significance; per the archive docs nobody knows how Upworthy calculated them.

## Limitations

- It's one publisher (Upworthy) from 2013-2015, so results might not apply to other sites or to now.
- Most headlines only got about 3,000 impressions, so a lot of the differences between headlines are just noise (only ~29% of pairs have a clear winner).
- We can't see the images (only their ids), so we can only compare headlines that used the same image.
- The story grouping is based on exact text matches, so a story could slip through if it was retested with completely new headlines and a different lede.

# Cleans the raw Upworthy data and saves the tables we use for modeling.
# Run from the repo folder:  python clean_data.py
#
# input:  data/raw/ (the 3 original csvs)
# output: data/cleaned/packages_clean.csv  - one row per package (headline + image version in a test)
#         data/cleaned/headline_arms.csv   - one row per headline within a test + image group
#         data/cleaned/pairs.csv           - all pairs of headlines within the same group
#
# CLEANING.md explains each step.

import hashlib
import html
import re
import unicodedata
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAW = Path("data/raw")
OUT = Path("data/cleaned")
PARTS = ["exploratory", "confirmatory", "holdout"]
TID = "clickability_test_id"

# the archive authors found a randomization bug in tests from these dates, so we drop them
BUG_START, BUG_END = "2013-06-25", "2014-01-10"

# split by story (60/15/10/15 of tests)
SPLITS = {"train": 0.60, "val": 0.15, "calib": 0.10, "test": 0.15}
SPLIT_SEED = 242
PAIR_SEED = 2026
CLEAR_GAP_ALPHA = 0.05


# step 1: load the 3 files
def load_raw():
    frames = []
    for part in PARTS:
        df = pd.read_csv(RAW / f"upworthy-archive-{part}-packages-03.12.2020.csv", low_memory=False)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])  # extra index column
        df["source_part"] = part
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# step 2: text cleaning
QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " "})
TAG = re.compile(r"<[a-zA-Z/!][^>]*>")


def clean_text(x):
    # remove html tags like <br>, fix &amp; etc, make quotes normal, remove extra spaces
    # (not lowercasing on purpose since ALL CAPS might matter)
    if not isinstance(x, str):
        return ""
    x = TAG.sub(" ", x)
    x = unicodedata.normalize("NFKC", html.unescape(x)).translate(QUOTES)
    return re.sub(r"\s+", " ", x).strip()


def short_hash(*parts):
    return hashlib.md5("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


# step 3: drop bad rows / tests
def clean_packages(raw):
    log = []

    def record(step, df):
        log.append((step, len(df), df[TID].nunique()))

    df = raw.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", format="mixed")
    record("raw", df)

    had_tags = df["headline"].fillna("").str.contains(TAG).sum()
    for col in ["headline", "excerpt", "lede"]:
        df[col] = df[col].map(clean_text)

    bad = (df[TID].isna() | (df["headline"] == "") | df["created_at"].isna()
           | (df["impressions"] <= 0) | (df["clicks"] < 0) | (df["clicks"] > df["impressions"]))
    df = df[~bad]
    record("drop invalid rows", df)

    df = df.drop_duplicates()
    record("drop exact duplicates", df)

    day = df["created_at"].dt.normalize()
    in_bug_window = day.between(pd.Timestamp(BUG_START), pd.Timestamp(BUG_END))
    bad_tests = df.loc[in_bug_window, TID].unique()
    df = df[~df[TID].isin(bad_tests)]
    record("drop randomization-bug tests", df)

    df = df[df.groupby(TID)[TID].transform("size") >= 2]
    record("drop tests with < 2 packages", df)

    df = df.copy()
    df["ctr"] = df["clicks"] / df["impressions"]
    print(f"  stripped HTML tags from {had_tags} headlines")
    for step, n, t in log:
        print(f"  {step:<32} {n:>8,} packages {t:>7,} tests")
    return df.sort_values([TID, "created_at"]).reset_index(drop=True)


# step 4: group tests into stories, then split
def norm_key(s):
    return s.str.lower().str.replace(r"[^a-z0-9 ]+", "", regex=True).str.split().str.join(" ")


def story_clusters(df):
    # if two tests share the exact same headline or the same (long) lede, treat them as the same story
    # uses union-find so A-B and B-C links put A, B and C together
    parent = {t: t for t in df[TID].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lede = norm_key(df["lede"])
    keys = [norm_key(df["headline"]), lede.where(lede.str.len() >= 60, "")]
    for key in keys:
        k = pd.DataFrame({"t": df[TID].values, "k": key.values})
        k = k[k.k != ""].drop_duplicates()
        for _, tests in k.groupby("k")["t"]:
            tests = tests.tolist()
            for t in tests[1:]:
                a, b = find(tests[0]), find(t)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return {t: find(t) for t in parent}


def assign_splits(df):
    tests = df.groupby(TID).agg(created_at=("created_at", "min")).reset_index()
    tests["story_cluster"] = tests[TID].map(story_clusters(df))
    clusters = (tests.groupby("story_cluster")
                     .agg(n_tests=(TID, "size"), month=("created_at", "min")).reset_index())
    clusters["month"] = clusters.month.dt.to_period("M").astype(str)

    rng = np.random.default_rng(SPLIT_SEED)
    names = list(SPLITS)
    cuts = np.cumsum(list(SPLITS.values()))
    assign = {}
    for _, m in clusters.groupby("month", sort=True):  # do it month by month so each split covers all dates
        m = m.iloc[rng.permutation(len(m))]
        mid = (m.n_tests.cumsum() - m.n_tests / 2) / m.n_tests.sum()
        idx = np.searchsorted(cuts, mid.values, side="right").clip(0, len(names) - 1)
        assign.update(dict(zip(m.story_cluster, [names[i] for i in idx])))
    tests["split"] = tests.story_cluster.map(assign)
    return tests[[TID, "story_cluster", "split"]]


# step 5: headline arms
def build_headline_arms(pk):
    # readers only saw the headline and image, so we compare headlines within the same test AND same image.
    # if the same headline + image appears twice in a test we add up the clicks/impressions
    p = pk.copy()
    p["eyecatcher_id"] = p["eyecatcher_id"].fillna("NO_IMAGE")
    p["group_id"] = [short_hash(t, e) for t, e in zip(p[TID], p["eyecatcher_id"])]
    arms = (p.groupby(["group_id", TID, "eyecatcher_id", "headline"], as_index=False)
              .agg(impressions=("impressions", "sum"), clicks=("clicks", "sum"),
                   n_packages_merged=("headline", "size"), source_part=("source_part", "first"),
                   created_at=("created_at", "min"), test_week=("test_week", "first"),
                   winner=("winner", "max"), split=("split", "first"),
                   story_cluster=("story_cluster", "first")))
    arms["n_headlines_in_group"] = arms.groupby("group_id")["headline"].transform("size")
    arms = arms[arms.n_headlines_in_group >= 2].copy()

    arms["arm_id"] = [short_hash(g, h) for g, h in zip(arms.group_id, arms.headline)]
    arms["ctr"] = arms.clicks / arms.impressions
    g = arms.groupby("group_id")
    arms["group_ctr"] = g.clicks.transform("sum") / g.impressions.transform("sum")
    arms["ctr_rel"] = arms.ctr / arms.group_ctr
    arm_logit = np.log((arms.clicks + 0.5) / (arms.impressions - arms.clicks + 0.5))
    grp_logit = np.log((arms.group_ctr * arms.impressions + 0.5)
                       / ((1 - arms.group_ctr) * arms.impressions + 0.5))
    arms["logit_vs_group"] = arm_logit - grp_logit
    arms["rank_in_group"] = g.ctr.rank(ascending=False, method="min").astype(int)
    arms = pd.concat([arms, text_features(arms.headline)], axis=1)
    first = ["arm_id", "group_id", TID, "story_cluster", "split", "source_part", "created_at",
             "test_week", "eyecatcher_id", "headline", "impressions", "clicks", "ctr", "group_ctr",
             "ctr_rel", "logit_vs_group", "rank_in_group", "n_headlines_in_group",
             "n_packages_merged", "winner"]
    rest = [c for c in arms.columns if c not in first]
    return arms[first + rest].sort_values(["group_id", "rank_in_group"]).reset_index(drop=True)


# step 6: simple text features for the baseline models
ACRONYMS = {"US", "USA", "UK", "TV", "OK", "CEO", "NFL", "NBA", "GOP", "FBI", "CIA", "NSA",
            "LGBT", "HIV", "AIDS", "NASA", "DC", "NYC", "LA", "UN", "EU", "GMO", "ISIS", "II"}


def text_features(h):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    words = h.str.findall(r"[A-Za-z0-9']+")
    f = pd.DataFrame(index=h.index)
    f["n_chars"] = h.str.len()
    f["n_words"] = words.map(len)
    f["mean_word_len"] = words.map(lambda w: np.mean([len(x) for x in w]) if w else 0.0)
    f["has_number"] = h.str.contains(r"\d").astype(int)
    f["starts_with_number"] = h.str.contains(r"^\s*\d").astype(int)
    f["is_question"] = h.str.contains(r"\?").astype(int)
    f["has_exclamation"] = h.str.contains("!").astype(int)
    f["has_colon"] = h.str.contains(":").astype(int)
    f["has_quote"] = h.str.contains("\"|'[A-Z]").astype(int)
    f["n_caps_words"] = h.map(lambda s: sum(w not in ACRONYMS for w in re.findall(r"\b[A-Z]{2,}\b", s)))
    f["has_caps_word"] = (f.n_caps_words > 0).astype(int)
    f["second_person"] = h.str.contains(r"(?i)\b(?:you|your|you're|yours|yourself)\b").astype(int)
    # case-sensitive so the country "US" doesn't count as "us"
    f["first_person"] = h.str.contains(r"\b(?:I|[Mm][Ee]|[Mm][Yy]|[Ww][Ee]|[Oo]ur|OUR|[Uu]s)\b").astype(int)
    f["demonstrative"] = h.str.contains(r"(?i)\b(?:this|these|that|here's|here is)\b").astype(int)
    f["curiosity_phrase"] = h.str.contains(
        r"(?i)\b(?:what happens|you won't|will blow|can't stop|never guess|the reason|why|how|"
        r"secret|surprising|amazing|incredible)\b").astype(int)
    f["negation"] = h.str.contains(r"(?i)\b(?:not|no|never|nothing|don't|can't|won't|isn't|aren't)\b").astype(int)
    f["title_case_share"] = words.map(lambda w: np.mean([x[:1].isupper() for x in w]) if w else 0.0)
    s = h.map(vader.polarity_scores)
    f["sentiment_compound"] = s.map(lambda d: d["compound"])
    f["sentiment_pos"] = s.map(lambda d: d["pos"])
    f["sentiment_neg"] = s.map(lambda d: d["neg"])
    return f


# step 7: pairs of headlines
def build_pairs(arms):
    rng = np.random.default_rng(PAIR_SEED)
    keep = ["arm_id", "headline", "impressions", "clicks", "ctr"]
    rows = [(gid, a, b) for gid, g in arms.groupby("group_id", sort=True)
            for a, b in combinations(g[keep].to_dict("records"), 2)]
    flip = rng.random(len(rows)) < 0.5  # randomly swap A and B so A wins about half the time
    out = []
    for (gid, a, b), f in zip(rows, flip):
        if f:
            a, b = b, a
        out.append({"group_id": gid, **{f"{k}_a": v for k, v in a.items()},
                    **{f"{k}_b": v for k, v in b.items()}})
    pairs = pd.DataFrame(out)
    meta = arms.drop_duplicates("group_id").set_index("group_id")[
        [TID, "story_cluster", "split", "created_at", "n_headlines_in_group"]]
    pairs = pairs.join(meta, on="group_id")
    pairs["ctr_diff"] = pairs.ctr_a - pairs.ctr_b
    pairs["tie"] = pairs.ctr_a == pairs.ctr_b
    pairs["a_wins"] = (pairs.ctr_a > pairs.ctr_b).astype(int)
    # two-proportion z-test to see if the difference is more than noise
    c1, n1, c2, n2 = pairs.clicks_a, pairs.impressions_a, pairs.clicks_b, pairs.impressions_b
    pool = (c1 + c2) / (n1 + n2)
    se = np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    z = np.where(se > 0, (c1 / n1 - c2 / n2) / se, 0.0)
    pairs["p_value"] = 2 * stats.norm.sf(np.abs(z))
    pairs["clear_gap"] = pairs.p_value < CLEAR_GAP_ALPHA
    first = ["group_id", TID, "story_cluster", "split", "created_at"]
    return pairs[first + [c for c in pairs.columns if c not in first]]


if __name__ == "__main__":
    print("loading raw data...")
    raw = load_raw()
    print("cleaning packages...")
    packages = clean_packages(raw)
    print("assigning story-level splits...")
    packages = packages.merge(assign_splits(packages), on=TID)
    print("building headline arms + features...")
    arms = build_headline_arms(packages)
    print("building pairs...")
    pairs = build_pairs(arms)

    OUT.mkdir(parents=True, exist_ok=True)
    pk_cols = [TID, "story_cluster", "split", "source_part", "created_at", "test_week", "headline",
               "eyecatcher_id", "impressions", "clicks", "ctr", "winner", "first_place", "significance"]
    packages[pk_cols].to_csv(OUT / "packages_clean.csv", index=False)
    arms.to_csv(OUT / "headline_arms.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)

    summary = pd.DataFrame({
        "tests": packages.groupby("split")[TID].nunique(),
        "headline_arms": arms.groupby("split").size(),
        "pairs": pairs.groupby("split").size(),
    }).reindex(list(SPLITS))
    print(summary.to_string())
    print(f"saved to {OUT}/")

"""Noise reduction with empirical-Bayes shrinkage (response to presentation feedback).

Run from the repo root:  python src/noise_check.py

Why shrinkage and not a Kalman filter: the archive stores ONE cumulative impression/click
count per headline, not a time series, so there is nothing to filter over time. With a single
observation, a Kalman update reduces to Bayesian shrinkage: each headline's relative CTR is
pulled toward its group average by k = tau^2 / (tau^2 + se^2), so noisy (low-traffic)
headlines are shrunk more.

A. Training: TF-IDF + Ridge (team's tuned settings) fit on raw vs shrunk targets, and with
   impression weights vs precision weights. Scored on validation pairwise accuracy (labels =
   observed winners, unchanged), with 95% CIs from a paired bootstrap over stories.
B. Decision analysis: replay with shrunk "true" CTRs instead of raw observed CTRs, re-tune the
   thresholds on the tuning stories, and compare policies on the reserved validation stories.
The test split is never used. Outputs: results/noise_check/
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "decision_analysis"))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from config import FEATURES, SEED
from common import dev_data
from evaluation import join_scores, pairwise_accuracy

OUT = os.path.join(ROOT, "results", "noise_check"); os.makedirs(OUT, exist_ok=True)
CFG = dict(alpha=10, min_df=2, ngram=(1, 2))          # team's tuned TF-IDF + Ridge
N_BOOT = 2000

arms, pairs = dev_data()
assert "test" not in set(arms.split) and "test" not in set(pairs.split)


def se2(clicks, imps):
    return 1 / (clicks + 0.5) + 1 / (imps - clicks + 0.5)


# ---- shrinkage strength, estimated on train only (method of moments)
tr = arms[arms.split == "train"]
tau2 = max(np.mean(tr.logit_vs_group ** 2) - np.mean(se2(tr.clicks, tr.impressions)), 1e-6)
arms["se2"] = se2(arms.clicks, arms.impressions)
arms["k"] = tau2 / (tau2 + arms.se2)
arms["y_shrunk"] = arms.k * arms.logit_vs_group
print(f"tau = {np.sqrt(tau2):.3f} log-odds; median shrinkage factor k = {arms.k.median():.2f} "
      f"(10th-90th pct {arms.k.quantile(.1):.2f}-{arms.k.quantile(.9):.2f})")

# ================================================================ A. training
train = arms[arms.split == "train"].reset_index(drop=True)
val_pairs = pairs[pairs.split == "val"]


def fit_and_score(target, weight):
    vec = TfidfVectorizer(min_df=CFG["min_df"], ngram_range=CFG["ngram"], sublinear_tf=True).fit(train.headline)
    sc = StandardScaler().fit(train[FEATURES])
    X = lambda d: sp.hstack([vec.transform(d.headline), sp.csr_matrix(sc.transform(d[FEATURES]))]).tocsr()
    w = train[weight] if weight != "impressions" else train.impressions
    rg = Ridge(alpha=CFG["alpha"], random_state=SEED).fit(X(train), train[target], sample_weight=w / w.mean())
    p = join_scores(val_pairs, pd.Series(rg.predict(X(arms)), index=arms.arm_id.values))
    return p, pairwise_accuracy(p)


def paired_ci(p_new, p_base, mask_col=None):
    keep = ~p_base.tie.values
    if mask_col: keep &= p_base[mask_col].values
    corr = lambda p: ((p.score_diff > 0) == (p.a_wins == 1)).astype(float).values[keep]
    d = corr(p_new) - corr(p_base)
    _, inv = np.unique(p_base.story_cluster.values[keep], return_inverse=True)
    k, c = np.bincount(inv, weights=d), np.bincount(inv)
    W = np.random.default_rng(1).poisson(1, (N_BOOT, len(k)))
    bs = (W @ k) / (W @ c)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


train["precision"] = 1 / (tau2 + train.se2)
variants = {
    "baseline (raw target, impression weights)": ("logit_vs_group", "impressions"),
    "shrunk target, impression weights": ("y_shrunk", "impressions"),
    "raw target, precision weights": ("logit_vs_group", "precision"),
    "shrunk target, precision weights": ("y_shrunk", "precision"),
}
res, base_p = [], None
print("\nA) TF-IDF + Ridge, validation pairwise accuracy")
for name, (target, weight) in variants.items():
    p, acc = fit_and_score(target, weight)
    if base_p is None: base_p = p
    d_all = paired_ci(p, base_p); d_clear = paired_ci(p, base_p, "clear_gap")
    res.append(dict(variant=name, acc_all=acc["all"], acc_clear_gap=acc["clear_gap"],
                    diff_all=d_all[0], diff_all_lo=d_all[1], diff_all_hi=d_all[2],
                    diff_clear=d_clear[0], diff_clear_lo=d_clear[1], diff_clear_hi=d_clear[2]))
    print(f"   {name:44s} all {100*acc['all']:.2f}  clear {100*acc['clear_gap']:.2f} | "
          f"diff all {100*d_all[0]:+.2f} [{100*d_all[1]:+.2f},{100*d_all[2]:+.2f}]  "
          f"clear {100*d_clear[0]:+.2f} [{100*d_clear[1]:+.2f},{100*d_clear[2]:+.2f}]")
pd.DataFrame(res).to_csv(os.path.join(OUT, "training_shrinkage.csv"), index=False)

# ================================================================ B. decision analysis
from inputs import load_data, split_validation
from policy import choices, fit_rule, replay, weights_for
from run_analysis import SCENARIOS, SEED as DSEED

models = ("distilbert", "tfidf_ridge")
data = load_data(models, "val")
arm = arms.set_index("arm_id")
shrunk_ctr = expit(logit(arm.group_ctr.clip(1e-6, 1 - 1e-6)) + arm.y_shrunk)
data_shrunk = data.assign(ctr_a=data.arm_id_a.map(shrunk_ctr).values, ctr_b=data.arm_id_b.map(shrunk_ctr).values)
assert data_shrunk[["ctr_a", "ctr_b"]].notna().all().all()
gap_raw = (data.ctr_a - data.ctr_b).abs().mean(); gap_shr = (data_shrunk.ctr_a - data_shrunk.ctr_b).abs().mean()
print(f"\nB) decision analysis: mean |CTR gap| per pair {1000*gap_raw:.2f} -> {1000*gap_shr:.2f} clicks per 1,000 after shrinkage")

rows = []
for label, d in [("raw observed CTRs (as presented)", data), ("shrunk CTRs (noise-reduced)", data_shrunk)]:
    tune, hold = split_validation(d, DSEED)
    training, _ = replay(tune, models, SCENARIOS[0], DSEED + 1, 512)
    prob, clicks, _ = training["distilbert"]
    rule, _ = fit_rule(prob, clicks, weights_for(tune))
    out, _ = replay(hold, models, SCENARIOS[0], DSEED + 2, 512)
    p, c, _ = out["distilbert"]; r = np.arange(len(p)); w = weights_for(hold)
    pol = {"always publish": c[:, 0], "always short test": c[:, 1], "always longer test": c[:, 2],
           f"confidence rule ({int(100*rule[0])}% / {int(100*rule[1])}%)": c[r, choices(p, rule)],
           "original 55% / 70% rule": c[r, choices(p, (0.55, 0.70))]}
    stories = hold.story_cluster.values; _, inv = np.unique(stories, return_inverse=True)
    W = np.random.default_rng(2026).poisson(1, (N_BOOT, inv.max() + 1))[:, inv] * w
    best_fixed = max(["always publish", "always short test", "always longer test"],
                     key=lambda k: np.average(pol[k], weights=w))
    rule_key = [k for k in pol if k.startswith("confidence rule")][0]
    diff = (pol[rule_key] - pol[best_fixed]) / 10
    bs = (W @ diff) / W.sum(1)
    for name, v in pol.items():
        rows.append(dict(truth=label, policy=name, clicks_per_1000=np.average(v, weights=w) / 10))
    rows.append(dict(truth=label, policy=f"rule minus best fixed ({best_fixed})",
                     clicks_per_1000=np.average(diff, weights=w), ci_low=np.percentile(bs, 2.5),
                     ci_high=np.percentile(bs, 97.5)))
dec = pd.DataFrame(rows)
dec.to_csv(os.path.join(OUT, "decision_shrinkage.csv"), index=False)
for t, g in dec.groupby("truth", sort=False):
    print(f"   {t}")
    for r_ in g.itertuples():
        ci = f"  [{r_.ci_low:+.3f}, {r_.ci_high:+.3f}]" if pd.notna(getattr(r_, "ci_low", np.nan)) else ""
        print(f"      {r_.policy:42s} {r_.clicks_per_1000:+.3f}{ci}" if "minus" in r_.policy else
              f"      {r_.policy:42s} {r_.clicks_per_1000:.3f}")
print(f"\nsaved {OUT}/")

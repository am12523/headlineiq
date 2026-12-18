"""Data-augmentation and learning-curve check for HeadlineIQ (TF-IDF ridge, team's tuned config).
Run from the repo root:  python3 src/augmentation_check.py
Uses only train for fitting and val for scoring; test is never read."""
import sys, warnings, os; warnings.filterwarnings("ignore")
OUT = "results/augmentation"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "src")
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from config import FEATURES, SEED
from common import dev_data
from evaluation import join_scores, pairwise_accuracy
from features import text_features

arms, pairs = dev_data()
assert "test" not in set(arms.split) and "test" not in set(pairs.split)
train = arms[arms.split == "train"].reset_index(drop=True)
val_pairs = pairs[pairs.split == "val"]
CFG = dict(alpha=10, min_df=2, ngram=(1, 2))           # the team's tuned TF-IDF ridge

def fit_and_score(tr):
    vec = TfidfVectorizer(min_df=CFG["min_df"], ngram_range=CFG["ngram"], sublinear_tf=True).fit(tr.headline)
    sc = StandardScaler().fit(tr[FEATURES])
    X = lambda d: sp.hstack([vec.transform(d.headline), sp.csr_matrix(sc.transform(d[FEATURES]))]).tocsr()
    rg = Ridge(alpha=CFG["alpha"], random_state=SEED).fit(X(tr), tr.logit_vs_group,
                                                          sample_weight=tr.impressions / tr.impressions.mean())
    s = pd.Series(rg.predict(X(arms)), index=arms.arm_id.values)
    p = join_scores(val_pairs, s)
    return p, pairwise_accuracy(p)

def story_ci(p_new, p_base, n=1000):
    """Paired bootstrap over stories for the accuracy difference (new - base)."""
    corr = lambda p: ((p.score_diff > 0) == (p.a_wins == 1)).astype(float).values
    m = ~p_base.tie.values if "tie" in p_base else np.ones(len(p_base), bool)
    d = corr(p_new)[m] - corr(p_base)[m]
    _, inv = np.unique(p_base.story_cluster.values[m], return_inverse=True)
    k = np.bincount(inv, weights=d); c = np.bincount(inv)
    W = np.random.default_rng(1).poisson(1, (n, len(k)))
    bs = (W @ k) / (W @ c)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

base_p, base = fit_and_score(train)
print(f"baseline (team config, full train): all {base['all']:.4f}  clear-gap {base['clear_gap']:.4f}")

# ---- 1. learning curve: fraction of training STORIES
print("\n1) learning curve (3 seeds each, val pairwise accuracy)")
stories = train.story_cluster.unique()
lc = []
for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    accs = []
    for seed in range(3 if frac < 1 else 1):
        keep = np.random.default_rng(seed).choice(stories, int(frac * len(stories)), replace=False)
        accs.append(fit_and_score(train[train.story_cluster.isin(keep)])[1])
    a = np.mean([x["all"] for x in accs]); c = np.mean([x["clear_gap"] for x in accs])
    lc.append((frac, a, c)); print(f"   {frac:>4.0%} of train stories: all {a:.4f}  clear-gap {c:.4f}")
pd.DataFrame(lc, columns=["train_story_fraction", "val_acc_all", "val_acc_clear_gap"]).to_csv(f"{OUT}/learning_curve.csv", index=False)

# ---- 2. text augmentation (train only); copies keep the original label and group
def rand_delete(words, rng, p=0.1):
    out = [w for w in words if rng.random() > p]
    return out if len(out) >= 2 else words
def rand_swap(words, rng):
    w = words[:]
    if len(w) >= 2:
        i, j = rng.choice(len(w), 2, replace=False); w[i], w[j] = w[j], w[i]
    return w
def augment(df, op, copies, seed=SEED, weight=1.0):
    rng = np.random.default_rng(seed); rows = []
    for _ in range(copies):
        new = df.copy()
        new["headline"] = [" ".join(op(h.split(), rng)) for h in df.headline]
        rows.append(new)
    aug = pd.concat(rows, ignore_index=True)
    aug = aug[aug.headline != df.headline.repeat(copies).values]        # drop unchanged copies
    aug[FEATURES] = text_features(aug.headline).values                   # recompute features on new text
    aug["impressions"] = aug.impressions * weight
    return pd.concat([df, aug], ignore_index=True)

aug_rows = []
print("\n2) augmentation (val pairwise accuracy; diff vs baseline with 95% CI over stories)")
for name, op in [("random deletion", rand_delete), ("random swap", rand_swap),
                 ("deletion + swap", lambda w, r: rand_swap(rand_delete(w, r), r))]:
    for copies, weight in [(1, 1.0), (1, 0.5), (2, 0.5)]:
        p, acc = fit_and_score(augment(train, op, copies, weight=weight))
        d, lo, hi = story_ci(p, base_p)
        aug_rows.append(dict(method=name, copies=copies, weight=weight, val_acc_all=acc["all"],
                             val_acc_clear_gap=acc["clear_gap"], diff_vs_baseline=d, ci_low=lo, ci_high=hi))
        print(f"   {name:16s} x{copies} (weight {weight}): all {acc['all']:.4f} clear {acc['clear_gap']:.4f} | "
              f"diff {100*d:+.2f} pts [{100*lo:+.2f}, {100*hi:+.2f}]")

pd.DataFrame(aug_rows).assign(baseline_acc_all=base["all"]).to_csv(f"{OUT}/augmentation_results.csv", index=False)

# ---- figure for slides
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "legend.frameon": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
lcd = pd.DataFrame(lc, columns=["f", "a", "c"])
ax1.plot(lcd.f * 100, lcd.c * 100, "o-", color=ORANGE, label="clear-gap pairs")
ax1.plot(lcd.f * 100, lcd.a * 100, "o-", color=BLUE, label="all pairs")
ax1.set(title="More real training data: small, shrinking gains", xlabel="share of training stories used (%)",
        ylabel="val pairwise accuracy (%)"); ax1.legend(loc="lower right")
r = pd.DataFrame(aug_rows); r["label"] = [f"{m}, {c} cop{'y' if c == 1 else 'ies'}" + (" (half weight)" if w < 1 else "")
                                          for m, c, w in zip(r.method, r.copies, r.weight)]
y = np.arange(len(r))[::-1]
ax2.hlines(y, 100 * r.ci_low, 100 * r.ci_high, color=BLUE, lw=2)
ax2.plot(100 * r.diff_vs_baseline, y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
ax2.axvline(0, color=GRAY, lw=1, ls="--")
ax2.set_yticks(y, r.label); ax2.grid(axis="y", visible=False)
ax2.set(title="Text augmentation: every variant hurt", xlabel="change in val pairwise accuracy vs no augmentation\n(percentage points, 95% CI over stories)")
fig.tight_layout(); fig.savefig(f"{OUT}/augmentation_check.png", dpi=170)
print(f"saved {OUT}/")

"""Step 2: evaluation functions shared by all models.

Convention: a model outputs one score per headline (arm_id). Higher = better,
on the logit_vs_group scale. A pair is "correctly predicted" if
(score_a > score_b) == a_wins. Pairs with tie=True are excluded.
"""
import numpy as np
import pandas as pd
from config import RESULTS, SEED


# ---------- single output format ----------
def save_scores(model_name, arm_ids, splits, scores):
    df = pd.DataFrame({"arm_id": arm_ids, "split": splits, "score": np.asarray(scores, float)})
    df.to_csv(RESULTS / f"scores_{model_name}.csv", index=False)
    return df


def load_scores(model_name):
    return pd.read_csv(RESULTS / f"scores_{model_name}.csv")


def join_scores(pairs, scores):
    """Add score_a, score_b, score_diff to the pairs. `scores`: arm_id/score DataFrame or Series."""
    s = scores.set_index("arm_id")["score"] if isinstance(scores, pd.DataFrame) else scores
    out = pairs.copy()
    out["score_a"] = out.arm_id_a.map(s)
    out["score_b"] = out.arm_id_b.map(s)
    out["score_diff"] = out.score_a - out.score_b
    return out


# ---------- metrics ----------
def _correct(pairs, score_by_arm=None):
    """0/1 vector of correct predictions, tie pairs excluded. Equal scores count as 0.5."""
    p = pairs[~pairs.tie]
    d = p.score_diff if score_by_arm is None else join_scores(p, score_by_arm).score_diff
    c = np.where(d > 0, p.a_wins == 1, p.a_wins == 0).astype(float)
    c[d.values == 0] = 0.5   # a model that cannot separate two headlines = coin flip
    return p, c


def pairwise_accuracy(pairs, score_by_arm=None):
    """Returns {'all': ..., 'clear_gap': ...}. If score_by_arm is None, `pairs` must
    already contain score_diff."""
    p, c = _correct(pairs, score_by_arm)
    cg = p.clear_gap.values.astype(bool)
    return {"all": c.mean(), "clear_gap": c[cg].mean()}


def brier_score(p_win, a_wins):
    p_win, a_wins = np.asarray(p_win, float), np.asarray(a_wins, float)
    return float(np.mean((p_win - a_wins) ** 2))


def weighted_mae(y_true, y_pred, impressions):
    """Impression-weighted MAE, plus the "predict 0" baseline."""
    y_true, y_pred, w = map(lambda x: np.asarray(x, float), (y_true, y_pred, impressions))
    return {"mae": float(np.average(np.abs(y_true - y_pred), weights=w)),
            "mae_zero": float(np.average(np.abs(y_true), weights=w))}


# ---------- bootstrap by story ----------
def _cluster_index(pairs, cluster):
    codes, uniq = pd.factorize(pairs[cluster])
    return codes, len(uniq)


def bootstrap_ci(metric_fn, pairs, n=1000, cluster="story_cluster", seed=SEED, alpha=0.05):
    """Percentile CI obtained by resampling whole stories (never single rows).
    metric_fn(pairs_df) -> float."""
    rng = np.random.default_rng(seed)
    codes, k = _cluster_index(pairs, cluster)
    groups = [np.flatnonzero(codes == i) for i in range(k)]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, k, k)
        idx = np.concatenate([groups[i] for i in pick])
        vals.append(metric_fn(pairs.iloc[idx]))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric_fn(pairs)), float(lo), float(hi)


def accuracy_ci(pairs_with_diff, n=1000, seed=SEED):
    """Fast version: accuracy (all pairs and clear_gap) with CIs (story bootstrap,
    implemented with per-story sums for speed)."""
    p, c = _correct(pairs_with_diff)
    codes, k = _cluster_index(p, "story_cluster")
    cg = p.clear_gap.values.astype(bool)
    S = np.bincount(codes, c, k); N = np.bincount(codes, None, k).astype(float)
    Sg = np.bincount(codes[cg], c[cg], k); Ng = np.bincount(codes[cg], None, k).astype(float)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n)])  # resampling counts
    out = {}
    for name, s, nn in [("all", S, N), ("clear_gap", Sg, Ng)]:
        boot = (W @ s) / (W @ nn)
        out[name] = (s.sum() / nn.sum(), *np.percentile(boot, [2.5, 97.5]))
    return out


def paired_bootstrap_diff(pairs_a, pairs_b, n=1000, seed=SEED, subset=None):
    """Accuracy difference (model A - model B) on the SAME pairs, with a 95% CI
    from a story bootstrap. Significant if the CI excludes 0.
    pairs_a / pairs_b: the same pairs, each with its own model's score_diff."""
    pa, ca = _correct(pairs_a); pb, cb = _correct(pairs_b)
    assert (pa.index == pb.index).all()
    m = np.ones(len(pa), bool) if subset is None else pa[subset].values.astype(bool)
    codes, k = _cluster_index(pa[m], "story_cluster")
    d = (ca - cb)[m]
    S = np.bincount(codes, d, k); N = np.bincount(codes, None, k).astype(float)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n)])
    boot = (W @ S) / (W @ N)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": S.sum() / N.sum(), "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)}

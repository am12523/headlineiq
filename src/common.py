"""Shared helpers: ready-to-use data, tuning log, pairwise logistic regression."""
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from config import FEATURES, RESULTS, SEED
from data import load_arms, load_pairs
from evaluation import join_scores, pairwise_accuracy, weighted_mae

_cache = {}


def dev_data():
    if not _cache:
        _cache["arms"], _cache["pairs"] = load_arms(), load_pairs()
    return _cache["arms"], _cache["pairs"]


def evaluate_scores(scores, arms, pairs, split="val"):
    """scores: Series indexed by arm_id. Returns accuracy (all pairs, clear_gap) and MAE."""
    p = join_scores(pairs[pairs.split == split], scores)
    acc = pairwise_accuracy(p)
    a = arms[arms.split == split]
    m = weighted_mae(a.logit_vs_group, a.arm_id.map(scores), a.impressions)
    return {"acc_all": acc["all"], "acc_clear": acc["clear_gap"], "mae": m["mae"], "mae_zero": m["mae_zero"]}


def log_trial(model, params, res):
    """Append one trial to results/tuning_log.csv (rule 7). Rule 8 (leak check) is enforced here."""
    row = pd.DataFrame([{"model": model, "params": str(params), "val_acc_all": round(res["acc_all"], 4),
                         "val_acc_clear_gap": round(res["acc_clear"], 4), "val_mae": round(res["mae"], 4)}])
    f = RESULTS / "tuning_log.csv"
    row.to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"  {model:14s} {str(params):70s} all={res['acc_all']:.4f} cg={res['acc_clear']:.4f} mae={res['mae']:.4f}")
    if res["acc_all"] > 0.81:
        raise RuntimeError("RÈGLE 8 : précision val > plafond de bruit -> fuite probable. Arrêt.")


def pair_design(pairs, arms, scaler, features=FEATURES):
    """X = standardized features of A minus those of B; y = a_wins; weight = min of the two impressions."""
    p = pairs[~pairs.tie]
    F = pd.DataFrame(scaler.transform(arms[features]), index=arms.arm_id, columns=features)
    X = F.loc[p.arm_id_a].values - F.loc[p.arm_id_b].values
    w = np.minimum(p.impressions_a, p.impressions_b).values.astype(float)
    return X, p.a_wins.values, w / w.mean()


def fit_pairwise_logreg(arms, pairs, C=1.0, penalty="l2", weighted=False):
    """Pairwise logistic regression, no intercept (A and B are symmetric).
    A headline's score is w.x (standardized features)."""
    tr_a, tr_p = arms[arms.split == "train"], pairs[pairs.split == "train"]
    scaler = StandardScaler().fit(tr_a[FEATURES])          # fitted on train only
    X, y, w = pair_design(tr_p, tr_a, scaler)
    clf = LogisticRegression(C=C, penalty=penalty, fit_intercept=False, max_iter=2000,
                             solver="liblinear", random_state=SEED)
    t = time.time()
    clf.fit(X, y, sample_weight=w if weighted else None)
    fit_time = time.time() - t
    score = pd.Series(scaler.transform(arms[FEATURES]) @ clf.coef_[0], index=arms.arm_id.values)
    return clf, scaler, score, fit_time

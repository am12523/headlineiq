"""4.3 CatBoost on the 20 features. Impression-weighted RMSE, early stopping on val.
Tuned one parameter at a time: depth -> learning_rate -> l2_leaf_reg; then a YetiRank variant."""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from catboost import CatBoostRegressor, CatBoostRanker, Pool
from config import FEATURES, MODELS, RESULTS, SEED
from common import dev_data, evaluate_scores, log_trial
from evaluation import save_scores

arms, pairs = dev_data()
tr = arms[arms.split == "train"].sort_values("group_id")
va = arms[arms.split == "val"].sort_values("group_id")


def fit(depth, learning_rate, l2_leaf_reg, loss="RMSE"):
    common = dict(depth=depth, learning_rate=learning_rate, l2_leaf_reg=l2_leaf_reg, iterations=3000,
                  random_seed=SEED, verbose=0, od_type="Iter", od_wait=100, thread_count=2)
    t = time.time()
    if loss == "RMSE":
        m = CatBoostRegressor(loss_function="RMSE", **common)
        m.fit(Pool(tr[FEATURES], tr.logit_vs_group, weight=tr.impressions),
              eval_set=Pool(va[FEATURES], va.logit_vs_group, weight=va.impressions), use_best_model=True)
    else:  # YetiRank: optimizes the ranking within each group_id
        m = CatBoostRanker(loss_function="YetiRank", **common)
        m.fit(Pool(tr[FEATURES], tr.logit_vs_group, group_id=tr.group_id),
              eval_set=Pool(va[FEATURES], va.logit_vs_group, group_id=va.group_id), use_best_model=True)
    ft = time.time() - t
    return m, pd.Series(m.predict(arms[FEATURES]), index=arms.arm_id.values), ft


cfg = dict(depth=6, learning_rate=0.1, l2_leaf_reg=3)
cache = {}
def run(**ch):
    c = {**cfg, **ch}; k = tuple(sorted(c.items()))
    if k not in cache:
        m, s, ft = fit(**c); r = evaluate_scores(s, arms, pairs)
        log_trial("catboost", {**c, "iters": m.get_best_iteration()}, r); cache[k] = (r, m, s, ft)
    return cache[k][0]["acc_all"]

for p, g in [("depth", [4, 6, 8]), ("learning_rate", [0.03, 0.1]), ("l2_leaf_reg", [1, 3, 10])]:
    cfg[p] = max(g, key=lambda v: run(**{p: v}))
run(loss="YetiRank")
key = max(cache, key=lambda k: cache[k][0]["acc_all"])
r, m, s, ft = cache[key]
print("Retenu :", dict(key), {k: round(v, 4) for k, v in r.items()}, f"temps={ft:.1f}s")
m.save_model(str(MODELS / "catboost.cbm"))
pd.Series({**dict(key), "fit_time": ft}).to_json(MODELS / "catboost_params.json")
save_scores("catboost", arms.arm_id.values, arms.split.values, arms.arm_id.map(s).values)

imp = pd.Series(m.get_feature_importance(), index=FEATURES).sort_values(ascending=False)
imp.to_csv(RESULTS / "catboost_importance.csv", header=["importance"])
print("\nImportance :\n", imp.round(1).head(10).to_string())

# Partial dependence (manual): set one feature for every val headline, average the prediction
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for a, f, grid in [(ax[0], "n_words", range(2, 26)), (ax[1], "has_number", [0, 1])]:
    pdv = []
    for v in grid:
        X = va[FEATURES].copy(); X[f] = v; pdv.append(m.predict(X).mean())
    a.plot(list(grid), pdv, marker="o"); a.set_xlabel(f); a.set_ylabel("prédiction moyenne")
    a.set_title(f"Dépendance partielle : {f}"); print(f, dict(zip(grid, np.round(pdv, 3))))
plt.tight_layout(); plt.savefig(RESULTS / "catboost_partial_dependence.png", dpi=120)

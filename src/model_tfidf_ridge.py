"""4.2 TF-IDF + Ridge on logit_vs_group (weight = impressions).
Tuned one parameter at a time: alpha -> min_df -> ngram_range -> with/without the 20 features."""
import warnings; warnings.filterwarnings("ignore")
import time, joblib
import numpy as np, pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from config import FEATURES, MODELS, RESULTS, SEED
from common import dev_data, evaluate_scores, log_trial
from evaluation import save_scores

arms, pairs = dev_data()
tr = arms[arms.split == "train"]


def build(alpha, min_df, ngram, use_feats):
    vec = TfidfVectorizer(min_df=min_df, ngram_range=ngram, sublinear_tf=True, lowercase=True)
    vec.fit(tr.headline)                                     # vocabulary learned on train only
    sc = StandardScaler().fit(tr[FEATURES]) if use_feats else None
    def X(df):
        m = vec.transform(df.headline)
        return sp.hstack([m, sp.csr_matrix(sc.transform(df[FEATURES]))]).tocsr() if use_feats else m
    t = time.time()
    rg = Ridge(alpha=alpha, random_state=SEED).fit(X(tr), tr.logit_vs_group, sample_weight=tr.impressions / tr.impressions.mean())
    ft = time.time() - t
    s = pd.Series(rg.predict(X(arms)), index=arms.arm_id.values)
    return {"vec": vec, "scaler": sc, "ridge": rg, "fit_time": ft}, s


cfg = dict(alpha=100, min_df=5, ngram=(1, 1), use_feats=True)
cache = {}
def run(**ch):
    c = {**cfg, **ch}; k = tuple(c.items())
    if k not in cache:
        m, s = build(**c); r = evaluate_scores(s, arms, pairs); log_trial("tfidf_ridge", c, r); cache[k] = (r, m, s)
    return cache[k][0]["acc_all"]

for param, grid in [("alpha", [1, 10, 100, 1000, 10000]), ("min_df", [2, 5, 20]),
                    ("ngram", [(1, 1), (1, 2)]), ("use_feats", [True, False])]:
    cfg[param] = max(grid, key=lambda v: run(**{param: v}))
r, m, s = cache[tuple(cfg.items())]
print("Retenu :", cfg, {k: round(v, 4) for k, v in r.items()})
m["config"] = cfg; m["features"] = FEATURES
joblib.dump(m, MODELS / "tfidf_ridge.joblib")
save_scores("tfidf_ridge", arms.arm_id.values, arms.split.values, arms.arm_id.map(s).values)

vocab = m["vec"].get_feature_names_out()
w = pd.Series(m["ridge"].coef_[:len(vocab)], index=vocab).sort_values()
pd.concat([w.head(20), w.tail(20)]).to_csv(RESULTS / "tfidf_top_terms.csv", header=["coef"])
print("\n20 termes les plus NÉGATIFS :", ", ".join(w.head(20).index))
print("20 termes les plus POSITIFS :", ", ".join(w.tail(20).index[::-1]))

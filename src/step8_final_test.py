"""Step 8: final evaluation on test, ONCE ONLY. Models and calibrations are frozen: no tuning."""
import warnings; warnings.filterwarnings("ignore")
import joblib, numpy as np, pandas as pd, scipy.sparse as sp
from catboost import CatBoostRegressor
from config import FEATURES, MODELS, RESULTS, SEED, NOISE_CEILING
from data import load_arms, load_pairs
from evaluation import join_scores, accuracy_ci, brier_score, weighted_mae

te_a, te_p = load_arms(["test"]), load_pairs(["test"])     # explicit permission given for step 8
print(f"Test : {len(te_a)} titres, {len(te_p)} paires, {te_a.story_cluster.nunique()} histoires")
idx = te_a.arm_id.values
S = {}
rng = np.random.default_rng(SEED)
S["baseline_random"] = pd.Series(rng.normal(size=len(te_a)), index=idx)
S["baseline_simple_rule"] = pd.Series((te_a.has_number + te_a.demonstrative - te_a.is_question - te_a.has_exclamation).values.astype(float), index=idx)
S["baseline_longest"] = pd.Series(te_a.n_chars.values.astype(float), index=idx)
lg = joblib.load(MODELS / "logreg.joblib")
S["logreg"] = pd.Series(lg["scaler"].transform(te_a[FEATURES]) @ lg["clf"].coef_[0], index=idx)
tf = joblib.load(MODELS / "tfidf_ridge.joblib")
X = tf["vec"].transform(te_a.headline)
if tf["config"]["use_feats"]: X = sp.hstack([X, sp.csr_matrix(tf["scaler"].transform(te_a[FEATURES]))]).tocsr()
S["tfidf_ridge"] = pd.Series(tf["ridge"].predict(X), index=idx)
cb = CatBoostRegressor(); cb.load_model(str(MODELS / "catboost.cbm"))
S["catboost"] = pd.Series(cb.predict(te_a[FEATURES]), index=idx)
# untuned logreg baseline: exact same fixed procedure (C=1, l2) as in step 3
from common import fit_pairwise_logreg
from data import load_arms as _la, load_pairs as _lp
tr_a, tr_p = _la(["train"]), _lp(["train"])
_, sc0, _, _ = fit_pairwise_logreg(tr_a, tr_p)      # identical deterministic refit (no new choices)
clf0 = fit_pairwise_logreg(tr_a, tr_p)[0]
S["baseline_logreg_features_untuned"] = pd.Series(sc0.transform(te_a[FEATURES]) @ clf0.coef_[0], index=idx)

rows = []
order = ["baseline_random", "baseline_simple_rule", "baseline_longest", "baseline_logreg_features_untuned",
         "logreg", "tfidf_ridge", "catboost"]
val = pd.read_csv(RESULTS / "comparison_val.csv").set_index("model")
for m in order:
    j = join_scores(te_p, S[m]); ci = accuracy_ci(j)
    jt = j[~j.tie]
    calp = RESULTS.parent / "models" / f"calibration_{m}.joblib"
    brier = brier_score(joblib.load(calp)["calibrator"].predict(jt.score_diff), jt.a_wins) if calp.exists() else 0.25
    mae = weighted_mae(te_a.logit_vs_group, te_a.arm_id.map(S[m]), te_a.impressions)["mae"] if m in ["tfidf_ridge", "catboost"] else np.nan
    rows.append({"model": m, "default_model": m == "tfidf_ridge",
                 "test_acc_all": ci["all"][0], "test_acc_all_ci": f"[{ci['all'][1]:.3f}, {ci['all'][2]:.3f}]",
                 "test_acc_clear_gap": ci["clear_gap"][0], "test_acc_clear_gap_ci": f"[{ci['clear_gap'][1]:.3f}, {ci['clear_gap'][2]:.3f}]",
                 "test_brier": brier, "test_mae": mae,
                 "val_acc_all": val.acc_all.get(m), "val_acc_clear_gap": val.acc_clear_gap.get(m), "note": ""})
    pd.DataFrame({"arm_id": idx, "split": "test", "score": S[m].values}).to_csv(RESULTS / f"scores_{m}_test.csv", index=False)
mae0 = weighted_mae(te_a.logit_vs_group, 0 * te_a.logit_vs_group, te_a.impressions)["mae"]
rows.append({"model": "distilbert", "default_model": False, "note":
             "NON ENTRAÎNÉ ICI (pas de GPU). Après Colab : python src/model_distilbert.py --score_test --name distilbert, puis python src/step8_add_distilbert.py"})
rows.append({"model": "baseline_zero (MAE)", "test_mae": mae0, "note": "MAE de la prédiction 0 pour tous"})
rows.append({"model": "noise_ceiling", "test_acc_all": NOISE_CEILING["all"], "test_acc_clear_gap": NOISE_CEILING["clear_gap"],
             "val_acc_all": .81, "val_acc_clear_gap": .98, "note": "plafond estimé dans FINDINGS.md"})
out = pd.DataFrame(rows)
out.loc[out.model == "tfidf_ridge", "note"] = ("MODÈLE PAR DÉFAUT, choisi sur VAL (results/model_choice.md), pas sur test. "
    "Les 4 modèles sont présentés pour qu'une autre personne puisse en préférer un autre sans refaire le test.")
out.round(4).to_csv(RESULTS / "final_test.csv", index=False)
print(out.drop(columns="note").round(4).to_string(index=False))

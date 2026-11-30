"""Run ONCE after Colab training: adds DistilBERT to results/final_test.csv.
Requires: results/scores_distilbert.csv (train/val/calib) and results/scores_distilbert_test.csv
(produced by: python src/model_distilbert.py --score_test --name distilbert).
Calibration is fitted on calib (method already fixed), never on test."""
import joblib, numpy as np, pandas as pd
from config import MODELS, RESULTS
from data import load_arms, load_pairs
from evaluation import join_scores, accuracy_ci, brier_score, weighted_mae, load_scores
from calibration import PlattNoIntercept, SymmetricIsotonic

method = open(MODELS / "calibration_method.txt").read().strip()
dev_p = load_pairs(["calib"]); dev_p = dev_p[~dev_p.tie]
sc = load_scores("distilbert")
c = join_scores(dev_p, sc)
f = (PlattNoIntercept if method == "platt" else SymmetricIsotonic)().fit(c.score_diff, c.a_wins)
joblib.dump({"method": method, "calibrator": f}, MODELS / "calibration_distilbert.joblib")

te_a, te_p = load_arms(["test"]), load_pairs(["test"])
st = pd.read_csv(RESULTS / "scores_distilbert_test.csv").set_index("arm_id").score
j = join_scores(te_p, st); ci = accuracy_ci(j); jt = j[~j.tie]
out = pd.read_csv(RESULTS / "final_test.csv")
r = out.model == "distilbert"
out.loc[r, ["test_acc_all", "test_acc_all_ci", "test_acc_clear_gap", "test_acc_clear_gap_ci", "test_brier", "test_mae", "note"]] = [
    ci["all"][0], f"[{ci['all'][1]:.3f}, {ci['all'][2]:.3f}]", ci["clear_gap"][0], f"[{ci['clear_gap'][1]:.3f}, {ci['clear_gap'][2]:.3f}]",
    brier_score(f.predict(jt.score_diff), jt.a_wins), weighted_mae(te_a.logit_vs_group, te_a.arm_id.map(st), te_a.impressions)["mae"],
    "entraîné sur Colab ; évalué une seule fois"]
out.round(4).to_csv(RESULTS / "final_test.csv", index=False); print(out[r].T)

"""4.1 Pairwise logistic regression. One parameter changed at a time:
1) C (l2, unweighted)  2) with/without weights  3) l2 vs l1 at each C."""
import warnings; warnings.filterwarnings("ignore")
import time, joblib
import pandas as pd
from config import FEATURES, MODELS, RESULTS
from common import dev_data, fit_pairwise_logreg, evaluate_scores, log_trial
from evaluation import save_scores

arms, pairs = dev_data()
results = {}

def trial(C, penalty, weighted):
    clf, sc, s, t = fit_pairwise_logreg(arms, pairs, C=C, penalty=penalty, weighted=weighted)
    r = evaluate_scores(s, arms, pairs); log_trial("logreg", dict(C=C, penalty=penalty, weighted=weighted), r)
    results[(C, penalty, weighted)] = (r, clf, sc, s, t)
    return r["acc_all"]

best_C = max([0.001, 0.01, 0.1, 1, 10], key=lambda C: trial(C, "l2", False))
best_w = max([False, True], key=lambda w: trial(best_C, "l2", w) if w else results[(best_C, "l2", False)][0]["acc_all"])
for C in [0.001, 0.01, 0.1, 1, 10]:
    trial(C, "l1", best_w)
key = max(results, key=lambda k: results[k][0]["acc_all"])
r, clf, sc, s, t = results[key]
print("Retenu :", key, r)
joblib.dump({"clf": clf, "scaler": sc, "features": FEATURES, "params": key, "fit_time": t}, MODELS / "logreg.joblib")
save_scores("logreg", arms.arm_id.values, arms.split.values, arms.arm_id.map(s).values)
coef = pd.Series(clf.coef_[0], index=FEATURES).sort_values()
coef.to_csv(RESULTS / "logreg_coefficients.csv", header=["coef"])
print("\nCoefficients (par écart-type de feature) :\n", coef.round(3).to_string())

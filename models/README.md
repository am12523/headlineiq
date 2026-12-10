# HeadlineIQ 
1. `from src.predict import predict; predict(titres, model="default"|"logreg"|"tfidf_ridge"|"catboost"|"distilbert")`. Default model : Distilbert.
2. `logreg.joblib` (clf + scaler ; score = scaler(X)·coef), `tfidf_ridge.joblib` (vec + scaler + ridge ; X = [tfidf | 20 features standardisées]), `catboost.cbm` (`CatBoostRegressor().load_model`), `distilbert.pt` (voir `src/model_distilbert.py`). Compute the 20 features with `src/features.py`.
3. **scores_<model>.csv** (in results/) : `arm_id, split, score`. Highest = best.
4. **pwin_<model>.csv** : one line per pairs of val. Columns : `group_id, arm_id_a, arm_id_b, score_diff, p_a_wins` (calibrée), `a_wins, clear_gap`.
5. **Calibration** : `calibration_<model>.joblib` contains `{"method": "platt", "calibrator"}`. Use : `p = calibrator.predict(score_a - score_b)`, gives P(A makes more views than B). Calibration is adjusted on the split calib, without intercept, so symmetrical : P(A>B) = 1 − P(B>A).
6. For Platt, P = sigmoid(a·Δscore), with a = 5,94 (tfidf_ridge), 0,90 (logreg) et 3,93 (catboost).
7. Limits : only one editor (Upworthy), 2013-15, american.
8. Probabilities only for titles with the same story and same image (not absolute CTR). 
9. Noise (≈ 3 100 impressions per title) : even perfect model can't go over ~81 % of pairwise accuracy.
10. Performances (all pairs / clear_gap) : tfidf 59,6 / 69,5 % ; logreg 56,0 / 62,6 % ; catboost 55,6 / 61,3 % (results/final_test.csv).

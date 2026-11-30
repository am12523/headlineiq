# Modèles HeadlineIQ — mode d'emploi
1. **Le plus simple** : `from src.predict import predict; predict(titres, model="default"|"logreg"|"tfidf_ridge"|"catboost"|"distilbert")`. Le modèle par défaut est `tfidf_ridge`, choisi sur val.
2. **Chargement direct** : `logreg.joblib` (clf + scaler ; score = scaler(X)·coef), `tfidf_ridge.joblib` (vec + scaler + ridge ; X = [tfidf | 20 features standardisées]), `catboost.cbm` (`CatBoostRegressor().load_model`), `distilbert.pt` (voir `src/model_distilbert.py`). Les 20 features se recalculent avec `src/features.py`.
3. **scores_<model>.csv** (dans results/) : `arm_id, split, score`. Plus haut = meilleur, à l'échelle de logit_vs_group. Seuls les écarts de score entre titres d'un même groupe ont un sens. Les scores de test sont dans `scores_<model>_test.csv`.
4. **pwin_<model>.csv** : une ligne par paire de val. Colonnes : `group_id, arm_id_a, arm_id_b, score_diff, p_a_wins` (calibrée), `a_wins, clear_gap`.
5. **Calibration** : `calibration_<model>.joblib` contient `{"method": "platt", "calibrator"}`. Usage : `p = calibrator.predict(score_a - score_b)`, qui donne P(A fait plus de clics que B). La calibration est ajustée sur le split calib, sans intercept, donc symétrique : P(A>B) = 1 − P(B>A).
6. Pour Platt, P = sigmoid(a·Δscore), avec a = 5,94 (tfidf_ridge), 0,90 (logreg) et 3,93 (catboost).
7. Limites : un seul éditeur (Upworthy), années 2013-15, public américain.
8. Les probabilités ne valent que pour des titres de la **même histoire** avec la **même image**. Ce n'est **pas** un CTR absolu.
9. Les étiquettes sont bruitées (≈ 3 100 impressions par titre) : même un modèle parfait ne dépasserait pas ~81 % de pairwise accuracy.
10. Performances sur test (toutes paires / clear_gap) : tfidf 59,6 / 69,5 % ; logreg 56,0 / 62,6 % ; catboost 55,6 / 61,3 % (results/final_test.csv).

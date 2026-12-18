# Models

1. **Using a model:** `from src.predict import predict; predict(headlines, model="default"|"logreg"|"tfidf_ridge"|"catboost"|"distilbert")`. The default model is DistilBERT.
2. **Files:** `logreg.joblib` (classifier + scaler; score = scaler(X)·coef), `tfidf_ridge.joblib` (vectorizer + scaler + ridge; X = [TF-IDF | 20 standardized features]), `catboost.cbm` (load with `CatBoostRegressor().load_model`). `distilbert.pt` is not in the repo because it is too big for GitHub (see `colab/distilbert_colab.md` and `src/model_distilbert.py`). The 20 features come from `src/features.py`.
3. **`results/scores_<model>.csv`:** columns `arm_id, split, score`. Higher = better.
4. **`results/pwin_<model>.csv`:** one row per validation pair. Columns `group_id, arm_id_a, arm_id_b, score_diff, p_a_wins` (calibrated), `a_wins, clear_gap`.
5. **Calibration:** `calibration_<model>.joblib` contains `{"method": "platt", "calibrator"}`. Use `p = calibrator.predict(score_a - score_b)` to get P(A gets more clicks than B). It is fit on the calib split with no intercept, so it is symmetric: P(A>B) = 1 − P(B>A).
6. For Platt scaling, P = sigmoid(a·Δscore), with a = 5.94 (tfidf_ridge), 0.90 (logreg) and 3.93 (catboost).
7. **Limits:** one publisher (Upworthy), 2013-15, US audience.
8. The probabilities only compare headlines for the same story and the same image. They are not absolute CTRs.
9. **Noise:** with about 3,100 impressions per headline, even a perfect model can't go above about 81% pairwise accuracy.
10. **Pairwise accuracy (all pairs / clear-gap pairs):**

| Model | Validation | Test |
| --- | --- | --- |
| DistilBERT | 63.6 / 76.8% | not scored (needs the GPU weights) |
| TF-IDF + Ridge | 60.7 / 71.4% | 59.6 / 69.5% |
| CatBoost | 56.3 / 61.9% | 55.6 / 61.3% |
| Logistic regression | 55.6 / 60.6% | 56.0 / 62.6% |

Sources: `results/comparison_val.csv`, `models/distilbert_info.json`, `results/final_test.csv`.

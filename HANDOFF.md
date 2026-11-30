# HANDOFF — Partie 2 (modélisation) → personnes 1, 3, 4, 5

Modèle par défaut : **tfidf_ridge**, choisi sur val (voir `results/model_choice.md`). Le test final a déjà été fait pour logreg, tfidf_ridge et catboost (`results/final_test.csv`). DistilBERT reste à entraîner sur Colab (`colab/distilbert_colab.md`).

## POUR LES PERSONNES 3 ET 4 (analyse de décision)
Où trouver les fichiers :
- [ ] Scores par titre : `results/scores_<model>.csv` (train/val/calib) et `results/scores_<model>_test.csv`. Colonnes : `arm_id, split, score`. Plus haut = meilleur.
- [ ] P(win) calibrée par paire de val : `results/pwin_<model>.csv` (colonne `p_a_wins`).
- [ ] Fonctions de calibration : `models/calibration_<model>.joblib`.

Comment brancher P(win) dans le simulateur :
```python
import joblib, pandas as pd
cal = joblib.load("models/calibration_tfidf_ridge.joblib")["calibrator"]
s = pd.read_csv("results/scores_tfidf_ridge.csv").set_index("arm_id").score
p = cal.predict(s[arm_a] - s[arm_b])          # P(A fait plus de clics que B)
```
- [ ] Pour un nouveau groupe de titres : `predict(titres, model=...)["p_win"]` donne directement la matrice P[i, j].
- [ ] Pour simuler un effet vrai en log-odds, utilise directement le score : tfidf, catboost et distilbert sont à l'échelle de logit_vs_group. Le score de logreg, lui, est à une autre échelle : passe par la calibration.

Ce qu'il reste à faire :
- [ ] (1) Faire tourner le simulateur avec chacun des 4 modèles + la baseline sans modèle (hasard / test A/B seul).
- [ ] (2) Comparer clics attendus, regret, et probabilité de choisir le meilleur titre.
- [ ] (3) Vérifier si le choix du modèle change l'action recommandée (publier, test court, test complet).
- [ ] (4) Si un autre modèle que tfidf_ridge donne des décisions significativement meilleures, le dire à la personne 2, qui changera le modèle par défaut. Le test est déjà fait pour les quatre, donc pas besoin de le refaire.
- [ ] (5) Analyses de sensibilité : trafic, confiance du modèle, écarts entre titres.

Chiffres utiles (FINDINGS.md et nos résultats) :
- ≈ 3 100 impressions par titre (2 100 à 5 400 le plus souvent) ; ≈ 4 titres par test ; écart-type des effets vrais ≈ 0,30 en log-odds.
- Seules 29 % des paires ont un gagnant clair au trafic normal. Plafond de bruit : 81 % toutes paires, 98 % sur clear_gap.
- Sur val, tfidf_ridge : regret moyen 0,233, contre 0,355 au hasard. Il désigne le meilleur titre observé dans 37 % des groupes (25 % au hasard). P(top-1 bat top-2) dépasse 60 % dans 22 % des groupes et 70 % dans 3 % des groupes (`results/decision_*.csv`).

## POUR LA PERSONNE 5 (application)
- [ ] Appel : `from src.predict import predict` puis `out = predict(["titre 1", "titre 2", ...], model="default")`. Les dépendances sont pandas, scikit-learn, catboost et vaderSentiment.
- [ ] Sorties : `headlines` (nettoyés et dédoublonnés), `scores` (relatifs, centrés sur 0), `ranking` (indices du meilleur au moins bon), `p_win` (matrice N×N), `p_top1_vs_top2`, `warnings` (titres vides ou doublons).
- [ ] À afficher : le classement, un score relatif (par exemple une barre, sans unité), « P(n°1 bat n°2) = 72 % », et plus tard l'action recommandée (publier / test court / test complet) une fois la règle livrée par 3 et 4.
- [ ] Le sélecteur de modèle accepte `"logreg" | "tfidf_ridge" | "catboost" | "distilbert"` (distilbert seulement après Colab).
- [ ] Cas gérés : liste vide, 1 seul titre (P(win) = None), titres vides, doublons. `python -m pytest src/` lance les tests.
- [ ] L'application ne doit PAS prétendre :
  - prédire un CTR absolu ou un nombre de clics ;
  - valoir pour des titres d'histoires ou d'images différentes ;
  - valoir hors Upworthy 2013-15 ;
  - remplacer un test A/B. Les probabilités dépassent rarement 70 %.

## POUR LA PERSONNE 1 (données)
Ce que j'ai utilisé :
- [x] `data/cleaned/headline_arms.csv` et `pairs.csv` (jamais modifiés), en particulier `split`, `story_cluster`, `group_id`, `logit_vs_group` (la cible), `impressions` (seulement comme poids), les 20 features texte, `created_at` (seulement pour le test de stabilité), et `tie` / `clear_gap` / `a_wins`.
- [x] La fonction `text_features` de `clean_data.py`, recopiée dans `src/features.py` (vérifiée : identique au fichier à 1e-15 près).

Anomalies trouvées (aucune n'est bloquante) :
- [ ] `logit_vs_group` n'est pas centré : sa moyenne pondérée vaut −0,046 au lieu de 0. Cela vient du lissage +0,5 et de la non-linéarité du logit. Sans effet sur le classement.
- [ ] 37 titres ont 0 clic et 17 ont moins de 100 impressions, ce qui donne des `logit_vs_group` extrêmes (jusqu'à −3,8). Ils ont peu de poids grâce à la pondération, mais on pourrait les signaler.
- [ ] Erreurs concentrées par histoire (par exemple, plusieurs paires « Tea Party » dans les erreurs). Le bootstrap par histoire en tient compte.
- [x] Contrôles OK : aucune histoire dans deux splits, aucune feature manquante, toutes les paires renvoient à des titres du même groupe et du même split, A gagne dans 49,8 % des paires.

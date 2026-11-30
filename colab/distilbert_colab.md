# DistilBERT sur Google Colab — cellules prêtes à copier

Prérequis : Colab > Exécution > Modifier le type d'exécution > **GPU T4**.
Le split test n'est chargé que dans la DERNIÈRE cellule, une seule fois, avec le modèle retenu.

## Cellule 1 — installer et récupérer le projet
```python
!pip -q install transformers vaderSentiment catboost
from google.colab import drive; drive.mount('/content/drive')
# Mets le dossier headlineiq/ (avec data/cleaned/, src/, models/, results/) dans ton Drive :
%cd /content/drive/MyDrive/headlineiq/src
import torch; print("GPU :", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```

## Cellule 2 — essai rapide (3 000 / 1 000 titres, ~1 min sur GPU)
```python
!python model_distilbert.py --quick --lr 5e-5 --epochs 2
from IPython.display import Image; Image("../results/loss_distilbert_quick.png")
```

## Cellule 3 — réglage sur tout le train (≈ 4 à 8 min par run sur T4), un paramètre à la fois
```python
for lr in ["2e-5", "5e-5"]:
    !python model_distilbert.py --lr {lr} --epochs 2
!tail -n 4 ../results/tuning_log.csv
```
Garde le meilleur lr (colonne val_acc_all), puis :
```python
BEST_LR = "2e-5"   # <- à remplacer par le meilleur
!python model_distilbert.py --lr {BEST_LR} --epochs 3
!python model_distilbert.py --lr {BEST_LR} --epochs 3 --with_feats   # variante 20 features avant la tête
!tail -n 6 ../results/tuning_log.csv
```

## Cellule 4 — figer le meilleur run sous le nom « distilbert » (choix sur VAL uniquement)
```python
import pandas as pd, shutil, json
log = pd.read_csv("../results/tuning_log.csv"); log = log[(log.model == "distilbert") & ~log.params.str.contains("'quick': True")]
best = log.sort_values("val_acc_all").iloc[-1]; print(best)
p = eval(best.params)
name = f"distilbert_lr{p['lr']}_ep{p['epochs']}{'_feats' if p['with_feats'] else ''}"
for ext in [".pt", "_info.json"]: shutil.copy(f"../models/{name}{ext}", f"../models/distilbert{ext}")
shutil.copy(f"../results/scores_{name}.csv", "../results/scores_distilbert.csv")
```

## Cellule 5 — calibration + comparaison val (mêmes scripts que les autres modèles)
```python
!python evaluate.py --all
```

## Cellule 6 — TEST FINAL DistilBERT (une seule fois, aucun réglage après)
```python
!python model_distilbert.py --score_test --name distilbert
!python step8_add_distilbert.py
```

## À me renvoyer (copier dans le dossier du projet)
- `models/distilbert.pt`, `models/distilbert_info.json` (temps d'entraînement), `models/calibration_distilbert.joblib`
- `results/scores_distilbert.csv`, `results/scores_distilbert_test.csv`, `results/pwin_distilbert.csv`
- `results/tuning_log.csv`, `results/loss_distilbert*.png`, `results/final_test.csv`, `results/comparison_val.csv`

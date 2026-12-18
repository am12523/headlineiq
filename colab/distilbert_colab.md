# DistilBERT on Google Colab: cells to copy

Before you start: Colab > Runtime > Change runtime type > **T4 GPU**.
The test split is only loaded in the LAST cell, once, with the chosen model.

## Cell 1: install and load the project
```python
!pip -q install transformers vaderSentiment catboost
from google.colab import drive; drive.mount('/content/drive')
# Put the headlineiq/ folder (with data/cleaned/, src/, models/, results/) in your Drive:
%cd /content/drive/MyDrive/headlineiq/src
import torch; print("GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```

## Cell 2: quick check (3,000 / 1,000 headlines, about 1 min on GPU)
```python
!python model_distilbert.py --quick --lr 5e-5 --epochs 2
from IPython.display import Image; Image("../results/loss_distilbert_quick.png")
```

## Cell 3: tuning on the full train set (about 4 to 8 min per run on a T4), one setting at a time
```python
for lr in ["2e-5", "5e-5"]:
    !python model_distilbert.py --lr {lr} --epochs 2
!tail -n 4 ../results/tuning_log.csv
```
Keep the best learning rate (column `val_acc_all`), then:
```python
BEST_LR = "2e-5"   # <- replace with the best one
!python model_distilbert.py --lr {BEST_LR} --epochs 3
!python model_distilbert.py --lr {BEST_LR} --epochs 3 --with_feats   # variant with the 20 features before the head
!tail -n 6 ../results/tuning_log.csv
```

## Cell 4: save the best run as "distilbert" (chosen on VAL only)
```python
import pandas as pd, shutil, json
log = pd.read_csv("../results/tuning_log.csv"); log = log[(log.model == "distilbert") & ~log.params.str.contains("'quick': True")]
best = log.sort_values("val_acc_all").iloc[-1]; print(best)
p = eval(best.params)
name = f"distilbert_lr{p['lr']}_ep{p['epochs']}{'_feats' if p['with_feats'] else ''}"
for ext in [".pt", "_info.json"]: shutil.copy(f"../models/{name}{ext}", f"../models/distilbert{ext}")
shutil.copy(f"../results/scores_{name}.csv", "../results/scores_distilbert.csv")
```

## Cell 5: calibration + validation comparison (same scripts as the other models)
```python
!python evaluate.py --all
```

## Cell 6: FINAL DistilBERT TEST (once only, no tuning afterwards)
```python
!python model_distilbert.py --score_test --name distilbert
!python step8_add_distilbert.py
```

## Files to copy back into the project folder
- `models/distilbert.pt` (too big for GitHub, keep it locally), `models/distilbert_info.json` (training time), `models/calibration_distilbert.joblib`
- `results/scores_distilbert.csv`, `results/scores_distilbert_test.csv`, `results/pwin_distilbert.csv`
- `results/tuning_log.csv`, `results/loss_distilbert*.png`, `results/final_test.csv`, `results/comparison_val.csv`

"""9.1 Prediction for the app.

    from predict import predict
    out = predict(["Headline A", "Headline B", "Headline C"], model="default")

Returns a dict:
  headlines  : unique cleaned headlines, in input order
  scores     : relative score per headline (higher = better; logit_vs_group scale for
               tfidf_ridge/catboost/distilbert). NOT an absolute CTR.
  ranking    : headline indices from best to worst
  p_win      : matrix P[i, j] = P(headline i gets more clicks than headline j), calibrated (diagonal = 0.5)
  p_top1_vs_top2 : P(1st beats 2nd), or None if there is only one headline
  warnings   : empty headlines skipped, duplicates merged
Only valid for headlines of the SAME story with the SAME image (Upworthy data 2013-15).
"""
import html, re, sys, unicodedata
from functools import lru_cache
from pathlib import Path
import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, MODELS
from features import text_features

DEFAULT_MODEL = "distilbert"        # chosen on val (results/model_choice.md)
AVAILABLE = ["logreg", "tfidf_ridge", "catboost", "distilbert"]

_TAG = re.compile(r"<[a-zA-Z/!][^>]*>")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", "…": "...", " ": " "})


def clean_text(x):
    """Same cleaning as clean_data.py."""
    if not isinstance(x, str): return ""
    x = unicodedata.normalize("NFKC", html.unescape(_TAG.sub(" ", x))).translate(_QUOTES)
    return re.sub(r"\s+", " ", x).strip()


@lru_cache(maxsize=None)
def _load(model):
    if model == "distilbert" and not (MODELS / "distilbert.pt").exists():
        raise FileNotFoundError("DistilBERT pas encore entraîné : voir colab/distilbert_colab.md")
    cal = joblib.load(MODELS / f"calibration_{model}.joblib")["calibrator"]
    if model == "logreg": m = joblib.load(MODELS / "logreg.joblib")
    elif model == "tfidf_ridge": m = joblib.load(MODELS / "tfidf_ridge.joblib")
    elif model == "catboost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(); m.load_model(str(MODELS / "catboost.cbm"))
    else:
        import torch; m = torch.load(MODELS / "distilbert.pt", map_location="cpu", weights_only=False)
    return m, cal


def _score(model, m, heads):
    F = text_features(heads)[FEATURES]
    if model == "logreg":
        return m["scaler"].transform(F) @ m["clf"].coef_[0]
    if model == "tfidf_ridge":
        import scipy.sparse as sp
        X = m["vec"].transform(heads)
        if m["config"]["use_feats"]: X = sp.hstack([X, sp.csr_matrix(m["scaler"].transform(F))]).tocsr()
        return m["ridge"].predict(X)
    if model == "catboost":
        return m.predict(F)
    # distilbert
    import torch, torch.nn as nn
    from transformers import AutoTokenizer, AutoModel
    class Model(nn.Module):
        def __init__(s, n):
            super().__init__(); s.bert = AutoModel.from_pretrained("distilbert-base-uncased")
            s.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768 + n, 1))
        def forward(s, ids, mask, ex):
            h = s.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            return s.head(torch.cat([h, ex], 1) if ex.shape[1] else h).squeeze(1)
    net = Model(len(FEATURES) if m["with_feats"] else 0); net.load_state_dict(m["state"]); net.eval()
    t = AutoTokenizer.from_pretrained("distilbert-base-uncased")(list(heads), padding=True, truncation=True, max_length=64, return_tensors="pt")
    ex = torch.tensor(m["scaler"].transform(F), dtype=torch.float32) if m["with_feats"] else torch.zeros(len(heads), 0)
    with torch.no_grad(): return net(t["input_ids"], t["attention_mask"], ex).numpy()


def predict(headlines, model="default"):
    model = DEFAULT_MODEL if model == "default" else model
    if model not in AVAILABLE: raise ValueError(f"model doit être 'default' ou l'un de {AVAILABLE}")
    warnings, heads, seen = [], [], set()
    for h in headlines or []:
        c = clean_text(h)
        if not c: warnings.append(f"titre vide ignoré : {h!r}"); continue
        if c in seen: warnings.append(f"doublon fusionné : {c!r}"); continue
        seen.add(c); heads.append(c)
    empty = {"model": model, "headlines": heads, "scores": [], "ranking": [], "p_win": np.zeros((0, 0)),
             "p_top1_vs_top2": None, "warnings": warnings}
    if not heads: return empty
    m, cal = _load(model)
    s = np.asarray(_score(model, m, heads), float)
    s = s - s.mean()                                   # relative: only differences between headlines are meaningful
    P = cal.predict((s[:, None] - s[None, :]).ravel()).reshape(len(s), len(s))
    np.fill_diagonal(P, 0.5)
    rank = list(np.argsort(-s, kind="stable"))
    return {"model": model, "headlines": heads, "scores": s.round(4).tolist(), "ranking": [int(i) for i in rank],
            "p_win": P.round(4), "p_top1_vs_top2": float(P[rank[0], rank[1]]) if len(s) > 1 else None,
            "warnings": warnings}


if __name__ == "__main__":   # example call
    ex = ["This Dad Asked His Daughter One Question. Her Answer Made Him Cry.",
          "Why Are We Still Ignoring Child Poverty?",
          "7 Facts About Child Poverty You Need To Know!"]
    for mod in ["default", "logreg", "catboost"]:
        r = predict(ex, model=mod)
        print(f"\n[{r['model']}] classement :")
        for k, i in enumerate(r["ranking"], 1): print(f"  {k}. ({r['scores'][i]:+.3f}) {r['headlines'][i]}")
        print(f"  P(1er bat 2e) = {r['p_top1_vs_top2']:.3f}")

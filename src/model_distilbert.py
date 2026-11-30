"""4.4 DistilBERT: regression head on logit_vs_group, impression-weighted MSE.

Examples:
  python model_distilbert.py --quick                       # quick run 3000/1000 (checks the code)
  python model_distilbert.py --lr 2e-5 --epochs 3          # full training (GPU recommended)
  python model_distilbert.py --lr 2e-5 --epochs 3 --with_feats
  python model_distilbert.py --score_test --name distilbert   # STEP 8 only: scores the test split
"""
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import StandardScaler
from config import FEATURES, MODELS, RESULTS, SEED
from data import load_arms

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true"); ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--with_feats", action="store_true")
ap.add_argument("--name", default=None); ap.add_argument("--score_test", action="store_true")
args = ap.parse_args()
torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Appareil :", dev)
name = args.name or ("distilbert_quick" if args.quick else f"distilbert_lr{args.lr}_ep{args.epochs}{'_feats' if args.with_feats else ''}")
MAXLEN, BS = 64, 32


class Model(nn.Module):
    def __init__(self, n_extra):
        super().__init__()
        self.bert = AutoModel.from_pretrained("distilbert-base-uncased")
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768 + n_extra, 1))
    def forward(self, ids, mask, extra):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]   # [CLS] vector
        return self.head(torch.cat([h, extra], 1) if extra.shape[1] else h).squeeze(1)


tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
def batches(df, scaler, shuffle=False):
    idx = np.random.permutation(len(df)) if shuffle else np.arange(len(df))
    for i in range(0, len(df), BS):
        d = df.iloc[idx[i:i + BS]]
        t = tok(list(d.headline), padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
        ex = torch.tensor(scaler.transform(d[FEATURES]), dtype=torch.float32) if scaler else torch.zeros(len(d), 0)
        yield (t["input_ids"].to(dev), t["attention_mask"].to(dev), ex.to(dev),
               torch.tensor(d.logit_vs_group.values, dtype=torch.float32, device=dev),
               torch.tensor(d.impressions.values / 3600.0, dtype=torch.float32, device=dev))


def predict(model, df, scaler):
    model.eval(); out = []
    with torch.no_grad():
        for ids, m, ex, _, _ in batches(df, scaler):
            out.append(model(ids, m, ex).cpu().numpy())
    return np.concatenate(out)


def wmse(model, df, scaler):
    p = predict(model, df, scaler); w = df.impressions.values
    return float(np.average((p - df.logit_vs_group.values) ** 2, weights=w))


if args.score_test:   # step 8: load the already-trained model, NO tuning
    ck = torch.load(MODELS / f"{name}.pt", map_location=dev, weights_only=False)
    model = Model(len(FEATURES) if ck["with_feats"] else 0).to(dev); model.load_state_dict(ck["state"])
    te = load_arms(["test"])
    pd.DataFrame({"arm_id": te.arm_id, "split": "test", "score": predict(model, te, ck["scaler"])}).to_csv(
        RESULTS / f"scores_{name}_test.csv", index=False)
    raise SystemExit("Scores test écrits.")

arms = load_arms()
tr, va = arms[arms.split == "train"], arms[arms.split == "val"]
if args.quick:
    tr, va = tr.sample(3000, random_state=SEED), va.sample(1000, random_state=SEED)
scaler = StandardScaler().fit(tr[FEATURES]) if args.with_feats else None
model = Model(len(FEATURES) if args.with_feats else 0).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = args.epochs * ((len(tr) + BS - 1) // BS)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / (0.06 * steps) if s < 0.06 * steps else max(0.0, (steps - s) / (0.94 * steps)))  # 6% warmup then linear decay

hist, best, bad, t0 = [], np.inf, 0, time.time()
evals_per_epoch = 4
eval_every = max(1, ((len(tr) + BS - 1) // BS) // evals_per_epoch)
step = 0
for ep in range(args.epochs):
    model.train(); run = []
    for ids, m, ex, y, w in batches(tr, scaler, shuffle=True):
        loss = (w * (model(ids, m, ex) - y) ** 2).sum() / w.sum()    # impression-weighted MSE
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        run.append(loss.item()); step += 1
        if step % eval_every == 0:
            vl = wmse(model, va, scaler); model.train()
            hist.append({"step": step, "epoch": step / (steps / args.epochs), "train_loss": float(np.mean(run[-eval_every:])), "val_loss": vl})
            print(f"  step {step}/{steps}  train {hist[-1]['train_loss']:.4f}  val {vl:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            if vl < best:   # early stopping: keep the best checkpoint on val
                best, bad = vl, 0
                torch.save({"state": model.state_dict(), "scaler": scaler, "with_feats": args.with_feats}, MODELS / f"{name}.pt")
            else:
                bad += 1
    if bad >= evals_per_epoch:   # no improvement for a whole epoch
        print("  early stopping"); break
train_time = time.time() - t0

ck = torch.load(MODELS / f"{name}.pt", map_location=dev, weights_only=False); model.load_state_dict(ck["state"])
pd.DataFrame(hist).to_csv(RESULTS / f"loss_{name}.csv", index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
h = pd.DataFrame(hist); plt.figure(figsize=(6, 3.5)); plt.plot(h.epoch, h.train_loss, label="train"); plt.plot(h.epoch, h.val_loss, label="val")
plt.xlabel("époque"); plt.ylabel("MSE pondérée"); plt.legend(); plt.title(name); plt.tight_layout(); plt.savefig(RESULTS / f"loss_{name}.png", dpi=120)

# train/val/calib scores (NOT test) in the step-2 format
sc = pd.DataFrame({"arm_id": arms.arm_id, "split": arms.split, "score": predict(model, arms, scaler)})
sc.to_csv(RESULTS / f"scores_{name}.csv", index=False)
from common import evaluate_scores, log_trial, dev_data
_, pairs = dev_data()
r = evaluate_scores(sc.set_index("arm_id").score, arms, pairs)
log_trial("distilbert", {"lr": args.lr, "epochs": args.epochs, "with_feats": args.with_feats, "quick": args.quick}, r)
json.dump({"train_time_s": train_time, "device": dev, **{k: float(v) for k, v in r.items()}}, open(MODELS / f"{name}_info.json", "w"))
print(f"Temps d'entraînement : {train_time:.0f}s")

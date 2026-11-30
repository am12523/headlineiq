"""Evaluation pipeline in one file: steps 1, 3, 5, 6 and 7.

Usage (run from the src/ folder):
  python evaluate.py --step 1     # data checks
  python evaluate.py --step 3     # baselines on val
  python evaluate.py --step 5     # calibration (fit on calib, checked on val)
  python evaluate.py --step 6     # comparison, stability, error analysis (val)
  python evaluate.py --step 7     # model choice rule + decision tests (val)
  python evaluate.py --all        # steps 1, 3, 5, 6, 7 in this order

The final test (step 8) is NOT in this file. It is run separately, once only:
  step8_final_test.py and step8_add_distilbert.py
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import FEATURES, MODELS, RESULTS, SEED
from data import load_arms, load_pairs
from common import dev_data, fit_pairwise_logreg
from evaluation import (load_scores, join_scores, accuracy_ci, paired_bootstrap_diff,
                        brier_score, weighted_mae, pairwise_accuracy, save_scores)
from calibration import PlattNoIntercept, SymmetricIsotonic


# ============================================================
# STEP 1: understand the data (train / val / calib only)
# ============================================================
def step1():
    arms, pairs = load_arms(), load_pairs()
    assert "test" not in set(arms.split) | set(pairs.split), "test split must not be loaded here"

    print("== Counts per split ==")
    for s in ["train", "val", "calib"]:
        a, p = arms[arms.split == s], pairs[pairs.split == s]
        print(f"{s:6s} headlines={len(a):6d} groups={a.group_id.nunique():6d} "
              f"pairs={len(p):6d} stories={a.story_cluster.nunique():5d} "
              f"ties={p.tie.sum():3d} clear_gap={p.clear_gap.mean():.1%}")

    print("\n== Checks ==")
    n_split = arms.groupby("story_cluster").split.nunique()
    print("stories in more than one split:", (n_split > 1).sum())
    print("missing feature values:", int(arms[FEATURES].isna().sum().sum()))
    print("duplicate arm_id:", arms.arm_id.duplicated().sum())
    lk = arms.set_index("arm_id")[["split", "group_id"]]
    for side in "ab":
        m = pairs[f"arm_id_{side}"].map(lk.split)
        print(f"pairs where arm_{side} not found: {m.isna().sum()}, "
              f"different split: {(m.notna() & (m != pairs.split)).sum()}")
        g = pairs[f"arm_id_{side}"].map(lk.group_id)
        print(f"pairs where arm_{side} is not in the same group_id: {(g != pairs.group_id).sum()}")
    print("share of A winning (ties excluded):", round(pairs[~pairs.tie].a_wins.mean(), 4))
    print("group_id spanning more than one story:",
          (arms.groupby("group_id").story_cluster.nunique() > 1).sum())

    print("\n== Distribution of logit_vs_group ==")
    print(arms.logit_vs_group.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(3).to_string())
    print("impression-weighted mean:", round(np.average(arms.logit_vs_group, weights=arms.impressions), 4))
    print("\n== Distribution of impressions ==")
    print(arms.impressions.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(0).to_string())
    print("headlines with < 100 impressions:", (arms.impressions < 100).sum())
    print("headlines with 0 clicks:", (arms.clicks == 0).sum())
    print("\n== Dates ==")
    print(arms.groupby("split").created_at.agg(["min", "max"]))


# ============================================================
# STEP 3: baselines on val, with story-bootstrap CIs
# ============================================================
def step3():
    arms, pairs = dev_data()
    idx = arms.arm_id.values
    rng = np.random.default_rng(SEED)
    baselines = {
        "random": pd.Series(rng.normal(size=len(arms)), index=idx),
        "simple_rule": pd.Series((arms.has_number + arms.demonstrative - arms.is_question
                                  - arms.has_exclamation).values.astype(float), index=idx),
        "longest": pd.Series(arms.n_chars.values.astype(float), index=idx),
        "logreg_features_untuned": fit_pairwise_logreg(arms, pairs)[2],
    }
    rows = []
    val_p = pairs[pairs.split == "val"]
    for name, s in baselines.items():
        ci = accuracy_ci(join_scores(val_p, s))
        rows.append({"model": name,
                     "acc_all": ci["all"][0], "acc_all_lo": ci["all"][1], "acc_all_hi": ci["all"][2],
                     "acc_clear": ci["clear_gap"][0], "acc_clear_lo": ci["clear_gap"][1],
                     "acc_clear_hi": ci["clear_gap"][2]})
        save_scores(f"baseline_{name}", idx, arms.split.values, s.values)
    df = pd.DataFrame(rows).round(4)
    df.to_csv(RESULTS / "baselines.csv", index=False)
    print(df.to_string(index=False))


# ============================================================
# STEP 5: calibration (fit on calib, compare methods on val)
# ============================================================
def step5():
    models_list = [m for m in ["logreg", "tfidf_ridge", "catboost", "distilbert"]
                   if (RESULTS / f"scores_{m}.csv").exists()]
    baselines = ["baseline_simple_rule", "baseline_longest", "baseline_logreg_features_untuned"]
    arms, pairs = dev_data()
    cal_p = pairs[(pairs.split == "calib") & ~pairs.tie]
    val_p = pairs[(pairs.split == "val") & ~pairs.tie]

    rows, store = [], {}
    for m in models_list + baselines:
        sc = load_scores(m)
        c, v = join_scores(cal_p, sc), join_scores(val_p, sc)
        for meth, cls in [("platt", PlattNoIntercept), ("isotonic", SymmetricIsotonic)]:
            f = cls().fit(c.score_diff, c.a_wins)
            p = f.predict(v.score_diff)
            rows.append({"model": m, "method": meth, "brier_val": brier_score(p, v.a_wins)})
            store[(m, meth)] = (f, p, v)
    br = pd.DataFrame(rows)
    print(br.pivot(index="model", columns="method", values="brier_val").round(5))
    mean_b = br[br.model.isin(models_list)].groupby("method").brier_val.mean()
    method = mean_b.idxmin()
    print(f"Method kept for all models (best on average on val): {method}  {mean_b.round(5).to_dict()}")

    for m in models_list + baselines:
        f, p, v = store[(m, method)]
        joblib.dump({"method": method, "calibrator": f}, MODELS / f"calibration_{m}.joblib")
        pd.DataFrame({"group_id": v.group_id, "arm_id_a": v.arm_id_a, "arm_id_b": v.arm_id_b,
                      "split": "val", "score_diff": v.score_diff, "p_a_wins": p,
                      "a_wins": v.a_wins, "clear_gap": v.clear_gap}
                     ).to_csv(RESULTS / f"pwin_{m}.csv", index=False)
        if method == "platt":
            print(f"  {m}: slope a = {f.a:.3f}")
    br.to_csv(RESULTS / "calibration_brier.csv", index=False)
    open(MODELS / "calibration_method.txt", "w").write(method)

    fig, axes = plt.subplots(1, len(models_list), figsize=(4 * len(models_list), 4), squeeze=False)
    for a, m in zip(axes[0], models_list):
        f, p, v = store[(m, method)]
        bins = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
        df = (pd.DataFrame({"p": p, "y": v.a_wins.values, "b": idx})
              .groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")))
        a.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        a.plot(df.p, df.y, "o-", label="model")
        a.set_xlim(0.2, 0.8); a.set_ylim(0.2, 0.8)
        a.set_title(f"{m}\nBrier={brier_score(p, v.a_wins):.4f}")
        a.set_xlabel("predicted P(A wins)"); a.set_ylabel("observed share of A wins"); a.legend(fontsize=8)
    plt.suptitle(f"Reliability diagrams (val, {method} calibration fitted on calib)")
    plt.tight_layout()
    plt.savefig(RESULTS / "calibration.png", dpi=120)


# ============================================================
# STEP 6: comparison on val, stability over time, error analysis
# ============================================================
def step6():
    arms, pairs = dev_data()
    val_p = pairs[pairs.split == "val"]
    val_a = arms[arms.split == "val"]
    ALL = ["baseline_random", "baseline_simple_rule", "baseline_longest",
           "baseline_logreg_features_untuned", "logreg", "tfidf_ridge", "catboost", "distilbert"]
    ALL = [m for m in ALL if (RESULTS / f"scores_{m}.csv").exists()]
    READ = {"baseline_random": "high", "baseline_simple_rule": "high", "baseline_longest": "high",
            "baseline_logreg_features_untuned": "high", "logreg": "high", "tfidf_ridge": "medium",
            "catboost": "medium", "distilbert": "low"}
    TIME = {"logreg": joblib.load(MODELS / "logreg.joblib")["fit_time"],
            "tfidf_ridge": joblib.load(MODELS / "tfidf_ridge.joblib")["fit_time"],
            "catboost": json.load(open(MODELS / "catboost_params.json"))["fit_time"]}
    if (MODELS / "distilbert_info.json").exists():
        TIME["distilbert"] = json.load(open(MODELS / "distilbert_info.json"))["train_time_s"]

    J, rows = {}, []
    for m in ALL:
        sc = load_scores(m).set_index("arm_id").score
        J[m] = join_scores(val_p, sc)
        ci = accuracy_ci(J[m])
        pw = RESULTS / f"pwin_{m}.csv"
        brier = (brier_score(*pd.read_csv(pw)[["p_a_wins", "a_wins"]].values.T)
                 if pw.exists() else 0.25)
        has_mae = m in ["tfidf_ridge", "catboost", "distilbert"]
        mae = (weighted_mae(val_a.logit_vs_group, val_a.arm_id.map(sc), val_a.impressions)["mae"]
               if has_mae else np.nan)
        rows.append({"model": m,
                     "acc_all": ci["all"][0], "acc_all_ci": f"[{ci['all'][1]:.3f}, {ci['all'][2]:.3f}]",
                     "acc_clear_gap": ci["clear_gap"][0],
                     "acc_clear_gap_ci": f"[{ci['clear_gap'][1]:.3f}, {ci['clear_gap'][2]:.3f}]",
                     "brier": brier, "mae": mae,
                     "mae_zero_baseline": weighted_mae(val_a.logit_vs_group, 0 * val_a.logit_vs_group,
                                                       val_a.impressions)["mae"],
                     "train_time_s": TIME.get(m, 0.0), "readability": READ[m]})
    rows.append({"model": "noise_ceiling", "acc_all": 0.81, "acc_clear_gap": 0.98, "readability": "-"})
    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(RESULTS / "comparison_val.csv", index=False)
    open(RESULTS / "comparison_val.md", "w").write(comp.round(4).to_markdown(index=False))
    print(comp.round(4).to_string(index=False))

    print("\n== Paired bootstrap (row minus column), all pairs and clear_gap ==")
    mods = [m for m in ALL if not m.startswith("baseline_r")]
    sig = []
    for i, a in enumerate(mods):
        for b in mods[i + 1:]:
            for sub in [None, "clear_gap"]:
                r = paired_bootstrap_diff(J[a], J[b], subset=sub)
                sig.append({"model_a": a, "model_b": b, "subset": sub or "all", **r})
    sig = pd.DataFrame(sig)
    sig.round(4).to_csv(RESULTS / "paired_bootstrap_val.csv", index=False)
    print(sig[sig.subset == "all"].round(4).to_string(index=False))

    # Bar chart
    mm = comp[comp.model != "noise_ceiling"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(mm))
    for k, (col, lab) in enumerate([("acc_all", "all pairs"), ("acc_clear_gap", "clear_gap")]):
        bounds = mm[col + "_ci"].str.strip("[]").str.split(", ")
        lo = bounds.map(lambda v: float(v[0]))
        hi = bounds.map(lambda v: float(v[1]))
        ax.bar(x + (k - .5) * .38, mm[col], .38, yerr=[mm[col] - lo, hi - mm[col]], capsize=3, label=lab)
    ax.axhline(.5, color="grey", ls="--", lw=1)
    ax.text(len(mm) - .5, .505, "chance 50%", fontsize=8, ha="right")
    ax.axhline(.81, color="red", ls=":", lw=1)
    ax.text(len(mm) - .5, .815, "noise ceiling 81%", fontsize=8, ha="right", color="red")
    ax.axhline(.98, color="darkred", ls=":", lw=1)
    ax.text(len(mm) - .5, .985, "clear_gap ceiling 98%", fontsize=8, ha="right", color="darkred")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("baseline_", "b:") for m in mm.model], rotation=20, fontsize=8)
    ax.set_ylim(.45, 1.0)
    ax.set_ylabel("pairwise accuracy (val)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(RESULTS / "comparison.png", dpi=120)

    # Stability over time (no retraining)
    print("\n== Stability: val 2013-14 vs 2015 ==")
    yr = pd.to_datetime(val_p.created_at, format="mixed").dt.year
    stab = []
    for m in ALL:
        for per, mask in [("2013-14", yr <= 2014), ("2015", yr == 2015)]:
            acc = pairwise_accuracy(J[m][mask.values])
            stab.append({"model": m, "period": per, "n_pairs": int(mask.sum()),
                         "acc_all": acc["all"], "acc_clear_gap": acc["clear_gap"]})
    stab = pd.DataFrame(stab)
    stab.round(4).to_csv(RESULTS / "stability_time.csv", index=False)
    print(stab.pivot(index="model", columns="period", values=["acc_all", "acc_clear_gap"]).round(4).to_string())

    # Error analysis of the best model
    best = comp[comp.model.isin(["logreg", "tfidf_ridge", "catboost", "distilbert"])].sort_values("acc_all").model.iloc[-1]
    pw = pd.read_csv(RESULTS / f"pwin_{best}.csv")
    cg = pw[pw.clear_gap].merge(val_p[["arm_id_a", "arm_id_b", "headline_a", "headline_b", "ctr_a", "ctr_b"]],
                                on=["arm_id_a", "arm_id_b"])
    cg["conf"] = (cg.p_a_wins - .5).abs()
    cg["correct"] = (cg.p_a_wins > .5) == (cg.a_wins == 1)
    wrong = cg[~cg.correct].nlargest(10, "conf")
    right = cg[cg.correct].nlargest(10, "conf")

    def fmt(d):
        out = []
        for _, r in d.iterrows():
            pred_w, pred_l = (r.headline_a, r.headline_b) if r.p_a_wins > .5 else (r.headline_b, r.headline_a)
            out.append(f"- P={max(r.p_a_wins, 1 - r.p_a_wins):.2f} | predicted winner: \"{pred_w}\"\n"
                       f"  against: \"{pred_l}\"  (CTR A={r.ctr_a:.4f}, B={r.ctr_b:.4f})")
        return "\n".join(out)

    conf = cg[cg.conf > cg.conf.quantile(.75)].copy()
    conf["pref"] = np.where(conf.p_a_wins > .5, conf.arm_id_a, conf.arm_id_b)
    conf["other"] = np.where(conf.p_a_wins > .5, conf.arm_id_b, conf.arm_id_a)
    feat = arms.set_index("arm_id")
    prof = []
    for f in ["n_words", "has_number", "demonstrative", "is_question", "second_person",
              "curiosity_phrase", "has_quote"]:
        d = feat.loc[conf.pref, f].values - feat.loc[conf.other, f].values
        prof.append({"feature": f,
                     "diff_pref_minus_other_when_wrong": d[~conf.correct.values].mean(),
                     "diff_when_right": d[conf.correct.values].mean()})
    prof = pd.DataFrame(prof).round(3)
    open(RESULTS / "error_analysis.md", "w").write(
        f"# Error analysis: {best} (val, clear_gap pairs)\n\n"
        f"## 10 most confident errors\n{fmt(wrong)}\n\n"
        f"## 10 most confident correct answers\n{fmt(right)}\n\n"
        f"## Profile (most confident quarter of clear_gap pairs; accuracy there = {conf.correct.mean():.3f})\n"
        f"{prof.to_markdown(index=False)}\n")
    print(f"\nBest model: {best}. clear_gap accuracy on the most confident quarter: {conf.correct.mean():.3f}")
    print(prof.to_string(index=False))


# ============================================================
# STEP 7: pre-registered choice rule + decision tests (val)
# ============================================================
def step7():
    arms, pairs = dev_data()
    va = arms[arms.split == "val"].copy()
    comp = pd.read_csv(RESULTS / "comparison_val.csv").set_index("model")
    sig = pd.read_csv(RESULTS / "paired_bootstrap_val.csv")
    MODS = [m for m in ["logreg", "tfidf_ridge", "catboost", "distilbert"] if m in comp.index]
    SIMPLICITY = {"logreg": 1, "catboost": 2, "tfidf_ridge": 2, "distilbert": 4}   # 1 = simplest
    READ = {"logreg": 3, "tfidf_ridge": 2, "catboost": 2, "distilbert": 1}        # 3 = most readable

    # --- Rule ---
    best = comp.loc[MODS, "acc_all"].idxmax()
    log = [f"1. Best val accuracy (all pairs): {best} ({comp.acc_all[best]:.4f})."]
    chosen = best
    for m in sorted(MODS, key=SIMPLICITY.get):
        if m != best and SIMPLICITY[m] < SIMPLICITY[best] and READ[m] > READ[best]:
            r = sig[((sig.model_a == best) & (sig.model_b == m)) | ((sig.model_a == m) & (sig.model_b == best))]
            r = r[r.subset == "all"].iloc[0]
            d = r["diff"] if r.model_a == best else -r["diff"]
            lo, hi = (r.lo, r.hi) if r.model_a == best else (-r.hi, -r.lo)
            log.append(f"2. {best} vs {m} (simpler and more readable): diff {d:+.4f}, "
                       f"95% CI [{lo:+.4f}, {hi:+.4f}], significant = {r.significant}.")
            if not r.significant:
                chosen = m
                log.append(f"   -> not significant, we keep {m}.")
    log.append(f"3. Default model: {chosen}.")
    print("\n".join(log))

    # --- Decision tests (a), (b), (c) ---
    S = {m: load_scores(m).set_index("arm_id").score for m in MODS}
    cal = {m: joblib.load(MODELS / f"calibration_{m}.joblib")["calibrator"] for m in MODS}
    for m in MODS:
        va[m] = va.arm_id.map(S[m])
    g = va.groupby("group_id")
    top = {m: g.apply(lambda d: d.arm_id.values[np.argmax(d[m].values)]) for m in MODS}
    top["oracle"] = g.apply(lambda d: d.arm_id.values[np.argmax(d.logit_vs_group.values)])

    agree = pd.DataFrame(index=MODS, columns=MODS, dtype=float)
    for a in MODS:
        for b in MODS:
            agree.loc[a, b] = (top[a] == top[b]).mean()
    print("\n(a) Agreement on the top recommended headline:\n", agree.round(3).to_string())

    lvg = va.set_index("arm_id").logit_vs_group
    story = g.story_cluster.first()
    rng = np.random.default_rng(SEED)
    reg_rows = []
    for m in MODS + ["random"]:
        if m == "random":
            rec = g.apply(lambda d: d.arm_id.values[rng.integers(len(d))])
        else:
            rec = top[m]
        regret = top["oracle"].map(lvg) - rec.map(lvg)
        hit = (rec == top["oracle"]).mean()
        codes, u = pd.factorize(story.loc[regret.index])
        k = len(u)
        S_sum = np.bincount(codes, regret.values, k)
        N = np.bincount(codes, None, k)
        W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(1000)])
        boot = (W @ S_sum) / (W @ N)
        reg_rows.append({"model": m, "regret_mean": regret.mean(),
                         "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                         "p_pick_best_observed": hit})
    reg = pd.DataFrame(reg_rows).round(4)
    reg.to_csv(RESULTS / "decision_regret_val.csv", index=False)
    print("\n(b) Ranking regret (logit_vs_group of best observed minus recommended):\n",
          reg.to_string(index=False))

    conf_rows = []
    for m in MODS:
        d = g[m].apply(lambda s: np.sort(s.values)[-1] - np.sort(s.values)[-2])
        p = cal[m].predict(d.values)
        conf_rows.append({"model": m, "median_p_top1_vs_top2": np.median(p),
                          **{f"share_gt_{int(t * 100)}": (p > t).mean() for t in [.6, .7, .8]}})
    conf = pd.DataFrame(conf_rows).round(4)
    conf.to_csv(RESULTS / "decision_confidence_val.csv", index=False)
    print("\n(c) Calibrated P(top-1 beats top-2):\n", conf.to_string(index=False))

    agree.round(3).to_csv(RESULTS / "decision_agreement_val.csv")
    open(RESULTS / "_step7_log.txt", "w").write("\n".join(log) + f"\nCHOSEN={chosen}\n")


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HeadlineIQ evaluation steps 1, 3, 5, 6, 7")
    parser.add_argument("--step", type=int, choices=[1, 3, 5, 6, 7], help="run one step")
    parser.add_argument("--all", action="store_true", help="run steps 1, 3, 5, 6, 7 in order")
    args = parser.parse_args()
    if not args.all and args.step is None:
        parser.error("use --step N or --all")
    steps = {1: step1, 3: step3, 5: step5, 6: step6, 7: step7}
    to_run = [1, 3, 5, 6, 7] if args.all else [args.step]
    for s in to_run:
        print(f"\n##### STEP {s} #####")
        steps[s]()
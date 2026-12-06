from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["group_id", "arm_id_a", "arm_id_b"]


def read_pairs(split):
    columns = KEYS + ["split", "story_cluster", "ctr_a", "ctr_b", "tie"]
    pairs = pd.read_csv(
        ROOT / "data/cleaned/pairs.csv",
        usecols=columns,
        dtype={key: str for key in KEYS + ["story_cluster"]},
    )
    pairs = pairs.loc[pairs["split"].eq(split) & ~pairs["tie"]].copy()
    if pairs.empty or pairs[KEYS + ["story_cluster"]].isna().any().any():
        raise ValueError(f"Missing pair or story data for {split}.")
    if not pairs[["ctr_a", "ctr_b"]].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError(f"Invalid historical CTR in {split}.")
    return pairs.sort_values(KEYS).reset_index(drop=True)


def read_probabilities(model, split, pairs):
    results = ROOT / "results"
    if split == "val":
        return pd.read_csv(
            results / f"pwin_{model}.csv",
            dtype={key: str for key in KEYS},
        ).query("split == 'val'")

    exported = results / f"pwin_{model}_test.csv"
    if exported.exists():
        data = pd.read_csv(exported, dtype={key: str for key in KEYS})
        if "split" in data:
            data = data.loc[data["split"].eq("test")]
        return data

    score_path = results / f"scores_{model}_test.csv"
    if not score_path.exists():
        raise FileNotFoundError(f"Need {exported.name} or {score_path.name} in results/.")

    scores = pd.read_csv(score_path, dtype={"arm_id": str})
    if "split" in scores and not scores["split"].eq("test").all():
        raise ValueError(f"{score_path.name} contains non-test scores.")
    scores = scores.set_index("arm_id", verify_integrity=True)["score"]
    diff = pairs["arm_id_a"].map(scores) - pairs["arm_id_b"].map(scores)
    if not np.isfinite(diff).all():
        raise ValueError(f"{score_path.name} is missing scores for held-out titles.")

    # The saved calibrator refers to the classes in the repo's src folder.
    sys.path.insert(0, str(ROOT / "src"))
    calibrator = joblib.load(
        ROOT / "models" / f"calibration_{model}.joblib"
    )["calibrator"]
    return pairs[KEYS].assign(p_a_wins=calibrator.predict(diff.to_numpy()))


def load_data(models, split):
    pairs = read_pairs(split)
    for model in models:
        probs = read_probabilities(model, split, pairs)
        pairs = pairs.merge(
            probs[KEYS + ["p_a_wins"]].rename(columns={"p_a_wins": model}),
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
        if not pairs[model].between(0, 1).all():
            raise ValueError(f"Missing or invalid {split} probabilities for {model}.")
    return pairs


def split_validation(data, seed):
    stories = np.array(sorted(data["story_cluster"].unique()))
    if len(stories) < 2:
        raise ValueError("Need at least two stories to split validation data.")

    shuffled = np.random.default_rng(seed).permutation(stories)
    tune_stories = shuffled[:max(1, int(0.7 * len(stories)))]
    tune = data["story_cluster"].isin(tune_stories)
    return data.loc[tune].copy(), data.loc[~tune].copy()
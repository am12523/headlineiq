"""Central configuration for HeadlineIQ (part 2: modeling)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cleaned"          # read-only, never modified
ARMS_CSV = DATA / "headline_arms.csv"
PAIRS_CSV = DATA / "pairs.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SEED = 242

# The only 20 features allowed as inputs (rule 4)
FEATURES = ["n_chars", "n_words", "mean_word_len", "has_number", "starts_with_number",
            "is_question", "has_exclamation", "has_colon", "has_quote", "n_caps_words",
            "has_caps_word", "second_person", "first_person", "demonstrative",
            "curiosity_phrase", "negation", "title_case_share", "sentiment_compound",
            "sentiment_pos", "sentiment_neg"]
TARGET = "logit_vs_group"
WEIGHT = "impressions"
DEV_SPLITS = ["train", "val", "calib"]   # the test split is off-limits before step 8
NOISE_CEILING = {"all": 0.81, "clear_gap": 0.98}

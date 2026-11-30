"""Recomputes the 20 text features EXACTLY like clean_data.py (copy of text_features),
so new headlines can be scored in predict.py."""
import re
import numpy as np
import pandas as pd

ACRONYMS = {"US", "USA", "UK", "TV", "OK", "CEO", "NFL", "NBA", "GOP", "FBI", "CIA", "NSA",
            "LGBT", "HIV", "AIDS", "NASA", "DC", "NYC", "LA", "UN", "EU", "GMO", "ISIS", "II"}


def text_features(h):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    h = pd.Series(list(h)).reset_index(drop=True)
    vader = SentimentIntensityAnalyzer()
    words = h.str.findall(r"[A-Za-z0-9']+")
    f = pd.DataFrame(index=h.index)
    f["n_chars"] = h.str.len()
    f["n_words"] = words.map(len)
    f["mean_word_len"] = words.map(lambda w: np.mean([len(x) for x in w]) if w else 0.0)
    f["has_number"] = h.str.contains(r"\d").astype(int)
    f["starts_with_number"] = h.str.contains(r"^\s*\d").astype(int)
    f["is_question"] = h.str.contains(r"\?").astype(int)
    f["has_exclamation"] = h.str.contains("!").astype(int)
    f["has_colon"] = h.str.contains(":").astype(int)
    f["has_quote"] = h.str.contains("\"|'[A-Z]").astype(int)
    f["n_caps_words"] = h.map(lambda s: sum(w not in ACRONYMS for w in re.findall(r"\b[A-Z]{2,}\b", s)))
    f["has_caps_word"] = (f.n_caps_words > 0).astype(int)
    f["second_person"] = h.str.contains(r"(?i)\b(?:you|your|you're|yours|yourself)\b").astype(int)
    f["first_person"] = h.str.contains(r"\b(?:I|[Mm][Ee]|[Mm][Yy]|[Ww][Ee]|[Oo]ur|OUR|[Uu]s)\b").astype(int)
    f["demonstrative"] = h.str.contains(r"(?i)\b(?:this|these|that|here's|here is)\b").astype(int)
    f["curiosity_phrase"] = h.str.contains(
        r"(?i)\b(?:what happens|you won't|will blow|can't stop|never guess|the reason|why|how|"
        r"secret|surprising|amazing|incredible)\b").astype(int)
    f["negation"] = h.str.contains(r"(?i)\b(?:not|no|never|nothing|don't|can't|won't|isn't|aren't)\b").astype(int)
    f["title_case_share"] = words.map(lambda w: np.mean([x[:1].isupper() for x in w]) if w else 0.0)
    s = h.map(vader.polarity_scores)
    f["sentiment_compound"] = s.map(lambda d: d["compound"])
    f["sentiment_pos"] = s.map(lambda d: d["pos"])
    f["sentiment_neg"] = s.map(lambda d: d["neg"])
    return f

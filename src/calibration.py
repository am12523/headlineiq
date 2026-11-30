"""Calibration functions: turn score_diff (A - B) into P(A wins).
Two methods, both symmetric: P(A>B) = 1 - P(B>A)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


class PlattNoIntercept:
    """P = sigmoid(a * score_diff), no intercept because A and B are assigned at random."""
    def fit(self, d, y):
        self.lr = LogisticRegression(fit_intercept=False, C=1e6).fit(np.asarray(d).reshape(-1, 1), y)
        self.a = float(self.lr.coef_[0, 0]); return self
    def predict(self, d):
        return 1 / (1 + np.exp(-self.a * np.asarray(d, float)))


class SymmetricIsotonic:
    """Isotonic regression fitted on symmetrized data (d, y) and (-d, 1-y)."""
    def fit(self, d, y):
        d, y = np.asarray(d, float), np.asarray(y, float)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(
            np.r_[d, -d], np.r_[y, 1 - y]); return self
    def predict(self, d):
        d = np.asarray(d, float)
        return 0.5 * (self.iso.predict(d) + 1 - self.iso.predict(-d))

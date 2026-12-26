"""
The three ways to estimate how much paint is in a sample, plus error bars.

1. Plain counting (classify-and-count): label every particle, count the paint.
   Biased whenever the classifier makes mistakes, because mistakes on the
   (much more common) grit and other-TiO2 particles pile up as fake paint.
2. Corrected counting (adjusted classify-and-count): measure how often the
   classifier confuses each class (on particles whose true class is known,
   e.g. SEM-verified), then undo those mistakes mathematically.
3. Whole-sample model: summarize ALL particle predictions in a sample as
   histograms (order does not matter, so it is permutation-invariant) and
   let a neural network learn to read the paint share directly. Trained on
   thousands of synthetic mixtures with known answers.

Error bars use split conformal prediction: measure each method's errors on
held-out mixtures with known answers, take the 90th-percentile error, and
use it as a +/- band. If the field resembles the calibration mixtures, the
true value lands inside the band about 90% of the time.
"""
import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config as C
from particles import paint_share


def make_classifier(kind, seed):
    if kind == "logistic":
        model = LogisticRegression(max_iter=2000)
    else:
        model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800,
                              early_stopping=True, random_state=seed)
    return make_pipeline(StandardScaler(), model)


def confusion_rates(clf, x_known, y_known):
    """M[i, j] = chance a particle of true class i is labelled as class j."""
    k = len(C.CLASSES)
    pred = clf.predict(x_known)
    M = np.zeros((k, k))
    for i in range(k):
        mask = y_known == i
        M[i] = np.bincount(pred[mask], minlength=k) / max(mask.sum(), 1)
    return M


def classify_and_count(pred_labels):
    return np.bincount(pred_labels, minlength=len(C.CLASSES)) / len(pred_labels)


def adjusted_count(pred_labels, M):
    """Undo known confusion: find shares p >= 0 (summing to 1) with M^T p = observed."""
    q = classify_and_count(pred_labels)
    k = len(q)
    A = np.vstack([M.T, 10.0 * np.ones(k)])     # heavy last row enforces sum = 1
    b = np.append(q, 10.0)
    p, _ = nnls(A, b)
    return p / p.sum() if p.sum() > 0 else q


class WholeSampleModel:
    """Permutation-invariant set model: histograms of predicted probabilities -> paint share."""

    def __init__(self, clf, M_lab, seed):
        self.clf = clf
        self.M = M_lab
        self.net = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=3000, alpha=1e-3, early_stopping=True,
            random_state=seed))

    def summarize(self, x):
        prob = self.clf.predict_proba(x)
        pred = prob.argmax(axis=1)
        edges = np.linspace(0, 1, C.HIST_BINS + 1)
        hists = [np.histogram(prob[:, j], bins=edges)[0] / len(x) for j in range(prob.shape[1])]
        cc = classify_and_count(pred)
        acc = adjusted_count(pred, self.M)
        # order-free summary of the whole sample (+ the two counting estimates as hints)
        return np.concatenate(hists + [prob.mean(axis=0), cc, acc])

    def fit(self, samples, truths):
        X = np.array([self.summarize(s) for s in samples])
        self.net.fit(X, 100 * paint_share(truths))     # learn in percent for stable training
        return self

    def predict(self, samples):
        X = np.array([self.summarize(s) for s in samples])
        return np.clip(self.net.predict(X) / 100, 0, 1)


def conformal_halfwidth(estimates, truths, alpha=C.ALPHA):
    """Split conformal: the (1 - alpha) quantile of absolute errors, with the finite-sample fix."""
    err = np.sort(np.abs(np.asarray(estimates) - np.asarray(truths)))
    n = len(err)
    k = min(int(np.ceil((n + 1) * (1 - alpha))) - 1, n - 1)
    return err[k]

"""
Runs all three experiments, saves figures and numbers to ../results/.

Experiment 1 (counting bias): field samples differ from the lab only in
  their mix of particles. Compares plain counting, corrected counting and
  the whole-sample model, for both classifiers and three difficulty levels.
Experiment 2 (weathering): field paint glows weaker than lab paint. Shows
  where lab-calibrated methods break, and that re-measuring error rates on
  SEM-verified field particles repairs corrected counting.
Experiment 3 (how many SEM particles): how the corrected estimate's error
  shrinks as more field particles are verified by electron microscope.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import config as C
from particles import make_particles, make_samples, balanced_labels, paint_share
from quantify import (make_classifier, confusion_rates, classify_and_count,
                      adjusted_count, WholeSampleModel, conformal_halfwidth)

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(C.SEED)


def pts(x):                      # fraction -> percentage points
    return 100 * np.asarray(x)


def build(kind, noise):
    """Train a classifier, measure its lab error rates, train the whole-sample model."""
    y = balanced_labels(C.TRAIN_PER_CLASS)
    clf = make_classifier(kind, C.SEED).fit(make_particles(y, noise, rng), y)
    y_cal = balanced_labels(C.LAB_CAL_PER_CLASS)
    M_lab = confusion_rates(clf, make_particles(y_cal, noise, rng), y_cal)
    tr_s, tr_t = make_samples(C.N_SETMODEL_TRAIN, noise, rng, paint_range=C.SETMODEL_PAINT_RANGE)
    wsm = WholeSampleModel(clf, M_lab, C.SEED).fit(tr_s, tr_t)
    au_s, au_t = make_samples(C.N_SETMODEL_TRAIN, noise, rng, paint_range=C.SETMODEL_PAINT_RANGE,
                              weathering_range=C.AUG_WEATHERING_RANGE)
    wsm_aug = WholeSampleModel(clf, M_lab, C.SEED).fit(au_s, au_t)
    return clf, M_lab, (wsm, wsm_aug)


def estimate_all(clf, M_lab, wsm, samples, M_field=None):
    preds = [clf.predict(s) for s in samples]
    out = {
        "plain_count": paint_share([classify_and_count(p) for p in preds]),
        "corrected_lab": paint_share([adjusted_count(p, M_lab) for p in preds]),
        "whole_sample": wsm[0].predict(samples),
        "whole_sample_aug": wsm[1].predict(samples),
    }
    if M_field is not None:
        out["corrected_field"] = paint_share([adjusted_count(p, M_field) for p in preds])
    return out, preds


def halfwidths(clf, M_lab, wsm, noise, M_field=None):
    """Size each method's 90% error bar on held-out synthetic mixtures (unweathered)."""
    cal_s, cal_t = make_samples(C.N_CONFORMAL_CAL, noise, rng)
    est, _ = estimate_all(clf, M_lab, wsm, cal_s, M_field)
    truth = paint_share(cal_t)
    return {m: conformal_halfwidth(v, truth) for m, v in est.items()}


def field_confusion(clf, noise, weathering, n_total):
    per = max(n_total // len(C.CLASSES), 1)
    y = balanced_labels(per)
    return confusion_rates(clf, make_particles(y, noise, rng, weathering), y)


results = {"exp1": {}, "exp2": {}, "exp3": {}}

# ---------------------------------------------------------------- Experiment 1
print("Experiment 1: counting bias")
best = None
for diff, noise in C.DIFFICULTY_NOISE.items():
    for kind in C.CLASSIFIERS:
        clf, M_lab, wsm = build(kind, noise)
        test_s, test_t = make_samples(C.N_TEST_SAMPLES, noise, rng)
        truth = paint_share(test_t)
        est, _ = estimate_all(clf, M_lab, wsm, test_s)
        low = (truth > 0) & (truth < C.LOW_PAINT)
        hw = halfwidths(clf, M_lab, wsm, noise)
        acc = (clf.predict(make_particles(balanced_labels(500), noise, rng))
               == balanced_labels(500)).mean()
        row = {"particle_accuracy": round(float(acc), 3)}
        for m, v in est.items():
            row[m] = {
                "mean_abs_error_pts": round(float(pts(np.abs(v - truth)).mean()), 2),
                "bias_pts": round(float(pts(v - truth).mean()), 2),
                "error_bar_pts": round(float(pts(hw[m])), 2),
                "coverage": round(float((np.abs(v - truth) <= hw[m]).mean()), 3),
                "low_paint_relative_error_pct": round(float(100 * np.mean(
                    np.abs(v[low] - truth[low]) / truth[low])), 1),
            }
        results["exp1"][f"{diff}/{kind}"] = row
        print(f"  {diff:6s} {kind:10s} acc={acc:.2f}  " + "  ".join(
            f"{m}: {row[m]['mean_abs_error_pts']} pts / {row[m]['low_paint_relative_error_pct']}% low" for m in est))
        if diff == "medium":
            score = row["whole_sample_aug"]["mean_abs_error_pts"]
            if best is None or score < best[0]:
                best = (score, kind, clf, M_lab, wsm, est, truth)

_, BEST_KIND, clf, M_lab, wsm, est_med, truth_med = best
noise = C.DIFFICULTY_NOISE["medium"]
results["best_classifier_medium"] = BEST_KIND

labels = {"plain_count": "Plain counting", "corrected_lab": "Corrected counting",
          "whole_sample": "Whole-sample model",
          "whole_sample_aug": "Whole-sample model (weathering-augmented)",
          "corrected_field": "Corrected (SEM field rates)"}

# Figure 1: relative error on realistic low-paint samples (<5% paint), per difficulty
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
methods = ["plain_count", "corrected_lab", "whole_sample"]
diffs = list(C.DIFFICULTY_NOISE)
for ax, kind in zip(axes, C.CLASSIFIERS):
    for k, m in enumerate(methods):
        vals = [results["exp1"][f"{d}/{kind}"][m]["low_paint_relative_error_pct"] for d in diffs]
        ax.bar(np.arange(len(diffs)) + (k - 1) * 0.27, vals, width=0.27, label=labels[m])
    accs = [results["exp1"][f"{d}/{kind}"]["particle_accuracy"] for d in diffs]
    ax.set_xticks(range(len(diffs)))
    ax.set_xticklabels([f"{d}\n({100*a:.0f}% particles right)" for d, a in zip(diffs, accs)])
    ax.set_title(f"Classifier: {kind.replace('_', ' ')}")
axes[0].set_ylabel("Relative error on samples with <5% paint (%)")
axes[0].legend(fontsize=8)
fig.suptitle("At realistic paint levels, plain counting is far off; correction and the whole-sample model cut the error")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_counting_bias.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Experiment 2
print("Experiment 2: weathering")
hw = halfwidths(clf, M_lab, wsm, noise)       # error bars sized on unweathered synthetic mixtures
mae = {m: [] for m in labels}
cov = {m: [] for m in labels}
for w in C.WEATHERING_LEVELS:
    s, t = make_samples(C.N_TEST_SAMPLES, noise, rng, weathering=w)
    truth = paint_share(t)
    est, preds = estimate_all(clf, M_lab, wsm, s)
    for m, v in est.items():
        mae[m].append(float(pts(np.abs(v - truth)).mean()))
        cov[m].append(float((np.abs(v - truth) <= hw[m]).mean()))
    # SEM field checks: average over several independent sets of 200 verified particles
    # (its error bars are sized on mixtures built from the same kind of field particles)
    m_err, m_cov = [], []
    cal_s, cal_t = make_samples(C.N_CONFORMAL_CAL, noise, rng, weathering=w)
    cal_preds = [clf.predict(x) for x in cal_s]
    for _ in range(C.FIELD_CAL_DRAWS):
        M_w = field_confusion(clf, noise, w, C.FIELD_CAL_N)
        hw_f = conformal_halfwidth(paint_share([adjusted_count(p, M_w) for p in cal_preds]),
                                   paint_share(cal_t))
        v = paint_share([adjusted_count(p, M_w) for p in preds])
        m_err.append(float(pts(np.abs(v - truth)).mean()))
        m_cov.append(float((np.abs(v - truth) <= hw_f).mean()))
    mae["corrected_field"].append(float(np.mean(m_err)))
    cov["corrected_field"].append(float(np.mean(m_cov)))
    print(f"  weathering {w:.1f}: " + "  ".join(
        f"{m} {mae[m][-1]:.2f} ({100*cov[m][-1]:.0f}%)" for m in labels))
results["exp2"] = {"weathering": C.WEATHERING_LEVELS, "mae_pts": mae, "coverage": cov,
                   "error_bar_pts": {m: float(pts(v)) for m, v in hw.items()}}

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
x = [round(1 - w, 1) for w in C.WEATHERING_LEVELS]
for m in labels:
    axes[0].plot(x, mae[m], "o-", label=labels[m])
    axes[1].plot(x, [100 * c for c in cov[m]], "o-", label=labels[m])
axes[0].set(xlabel="Glow lost to weathering (fraction)", ylabel="Mean error (percentage points)",
            title="Error as field paint weathers")
axes[1].axhline(100 * (1 - C.ALPHA), color="k", ls="--", lw=1, label="Promised 90%")
axes[1].set(xlabel="Glow lost to weathering (fraction)", ylabel="Error bars containing truth (%)",
            title="Do the 90% error bars hold?", ylim=(0, 105))
axes[0].legend(fontsize=8)
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_weathering.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Experiment 3
print("Experiment 3: SEM sample size")
s, t = make_samples(300, noise, rng, weathering=C.SEM_TEST_WEATHERING)
truth = paint_share(t)
preds = [clf.predict(x) for x in s]
plain = float(pts(np.abs(paint_share([classify_and_count(p) for p in preds]) - truth)).mean())
curve_mean, curve_sd = [], []
for n in C.SEM_SIZES:
    errs = []
    for _ in range(C.SEM_REPEATS):
        M = field_confusion(clf, noise, C.SEM_TEST_WEATHERING, n)
        est = paint_share([adjusted_count(p, M) for p in preds])
        errs.append(float(pts(np.abs(est - truth)).mean()))
    curve_mean.append(float(np.mean(errs)))
    curve_sd.append(float(np.std(errs)))
    print(f"  {n:4d} SEM particles: error {curve_mean[-1]:.2f} +/- {curve_sd[-1]:.2f} pts")
results["exp3"] = {"sem_particles": C.SEM_SIZES, "mae_mean_pts": curve_mean,
                   "mae_sd_pts": curve_sd, "plain_count_mae_pts": plain,
                   "weathering": C.SEM_TEST_WEATHERING}

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(C.SEM_SIZES, curve_mean, yerr=curve_sd, fmt="o-", capsize=3,
            label="Corrected counting (SEM field rates)")
ax.axhline(plain, color="tab:red", ls="--", label="Plain counting")
ax.set_xscale("log")
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks(C.SEM_SIZES)
ax.set_xticklabels(C.SEM_SIZES)
ax.set(xlabel="Field particles verified by SEM", ylabel="Mean error (percentage points)",
       title="How many SEM-verified particles are needed?")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_sem_sample_size.png"), dpi=200)
plt.close(fig)

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved figures and results.json to", os.path.abspath(OUT))

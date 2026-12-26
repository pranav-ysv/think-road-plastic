"""
All design decisions for the simulation live in this one file.

Every number here is an ASSUMPTION chosen from qualitative physics
(paint glows under UV, glass does not, TiO2 absorbs near-UV light).
They are placeholders until real measurements replace them, so the
simulation tests the statistics of the method, not the device itself.
Change any value here and rerun run_all.py.
"""

SEED = 42

# ---------------------------------------------------------------------
# Particle classes and their average measured values (0-1 scale)
#   glow  = UV-induced infrared glow (TiO2 luminescence)
#   uv    = near-UV (395 nm) reflectance (TiO2 absorbs, so it looks dark)
#   vis   = visible brightness
# ---------------------------------------------------------------------
CLASSES = ["glass", "white_paint", "composite", "other_tio2", "grit"]
PAINT_CLASSES = ["white_paint", "composite"]   # what counts as road-marking paint

CLASS_MEANS = {
    #               glow   uv    vis
    "glass":       (0.05, 0.80, 0.75),
    "white_paint": (0.60, 0.15, 0.85),
    "composite":   (0.45, 0.40, 0.85),   # bead stuck in paint: a mix of both
    "other_tio2":  (0.50, 0.20, 0.70),   # house paint, tire bits with TiO2: the hard confusion
    "grit":        (0.08, 0.45, 0.35),
}

# Real road grit is not all dark: a small share is bright or naturally
# luminescent minerals (e.g. natural rutile), which can look like paint.
GRIT_BRIGHT_FRACTION = 0.08
GRIT_BRIGHT_MEAN = (0.35, 0.30, 0.60)

# How spread out each class is (higher = classes overlap more)
DIFFICULTY_NOISE = {"easy": 0.05, "medium": 0.09, "hard": 0.13}

# ---------------------------------------------------------------------
# Lab vs field
# ---------------------------------------------------------------------
TRAIN_PER_CLASS = 1500      # lab training particles per class (balanced)
LAB_CAL_PER_CLASS = 200     # lab particles used to measure the classifier's error rates

# Field sample composition (drawn fresh for every sample)
SAMPLE_SIZE = 500           # particles per imaged sample
PAINT_RANGE = (0.01, 0.20)  # road-paint share of all particles
COMPOSITE_SHARE = (0.2, 0.4)  # share of the paint that is still bead-in-paint
OTHER_TIO2_RANGE = (0.01, 0.05)
GLASS_RANGE = (0.05, 0.20)
# grit fills the rest

N_TEST_SAMPLES = 1000       # field samples per test condition
N_SETMODEL_TRAIN = 3000     # synthetic mixtures used to train the whole-sample model
SETMODEL_PAINT_RANGE = (0.0, 0.30)  # wider range so the model is not tied to one prevalence
N_CONFORMAL_CAL = 500       # synthetic mixtures used to size the error bars
ALPHA = 0.10                # 90% error bars
LOW_PAINT = 0.05            # 'low paint' samples (typical road dust) for relative error

# Weathering: field paint glows weaker and everything gets dirtier
WEATHERING_LEVELS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]   # 1.0 = like new
DIRT_DIMMING = 0.15         # visible brightness drops by up to 15% at worst weathering

# SEM verification (field particles checked by electron microscope)
FIELD_CAL_N = 200           # particles checked by SEM, split evenly across classes
FIELD_CAL_DRAWS = 10        # repeat the SEM draw to average out luck
SEM_SIZES = [25, 50, 100, 200, 400, 800]
SEM_REPEATS = 50
SEM_TEST_WEATHERING = 0.7

# Whole-sample model trained on synthetic mixtures with simulated weathering
# (glow randomly dimmed), to test whether augmentation makes it robust.
AUG_WEATHERING_RANGE = (0.5, 1.0)

# Classifiers to compare
CLASSIFIERS = ["logistic", "neural_net"]
HIST_BINS = 8               # bins per class in the whole-sample model's input

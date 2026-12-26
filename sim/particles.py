"""
Generates simulated particles and samples.

Big idea: each particle is just a few measured values (glow, near-UV
reflectance, visible brightness) drawn around its class average. A
"sample" is a bag of particles mixed in known proportions, so the true
answer is always known and every method can be scored exactly.
"""
import numpy as np
import config as C

CLASS_IDX = {c: i for i, c in enumerate(C.CLASSES)}
PAINT_IDX = [CLASS_IDX[c] for c in C.PAINT_CLASSES]
TIO2_IDX = [CLASS_IDX[c] for c in ("white_paint", "composite", "other_tio2")]
MEANS = np.array([C.CLASS_MEANS[c] for c in C.CLASSES])   # shape (5, 3)


def make_particles(labels, noise, rng, weathering=1.0):
    """Measured values for a list of class labels (+ an IR/visible ratio feature)."""
    centers = MEANS[labels].copy()
    grit = np.flatnonzero(labels == CLASS_IDX["grit"])
    bright = grit[rng.random(len(grit)) < C.GRIT_BRIGHT_FRACTION]
    centers[bright] = C.GRIT_BRIGHT_MEAN                        # bright/luminescent minerals
    x = centers + rng.normal(0, noise, size=(len(labels), 3))
    if weathering < 1.0:
        tio2 = np.isin(labels, TIO2_IDX)
        x[tio2, 0] *= weathering                                # weaker glow
        x[:, 2] *= 1 - C.DIRT_DIMMING * (1 - weathering) / 0.5  # dirtier, dimmer
    x = np.clip(x, 0.0, 1.0)
    ratio = x[:, 0] / (x[:, 2] + 0.05)                          # physics-based extra feature
    return np.column_stack([x, ratio])


def balanced_labels(per_class):
    return np.repeat(np.arange(len(C.CLASSES)), per_class)


def field_proportions(rng, paint_range=C.PAINT_RANGE):
    """Random but realistic class proportions for one field sample."""
    paint = rng.uniform(*paint_range)
    comp = paint * rng.uniform(*C.COMPOSITE_SHARE)
    other = rng.uniform(*C.OTHER_TIO2_RANGE)
    glass = rng.uniform(*C.GLASS_RANGE)
    grit = max(1.0 - paint - other - glass, 0.0)
    p = np.zeros(len(C.CLASSES))
    p[CLASS_IDX["white_paint"]] = paint - comp
    p[CLASS_IDX["composite"]] = comp
    p[CLASS_IDX["other_tio2"]] = other
    p[CLASS_IDX["glass"]] = glass
    p[CLASS_IDX["grit"]] = grit
    return p / p.sum()


def make_samples(n_samples, noise, rng, weathering=1.0, paint_range=C.PAINT_RANGE,
                 weathering_range=None):
    """A list of samples. Returns features per sample and the true class shares.
    If weathering_range is given, each sample gets its own random weathering
    (used only to augment the whole-sample model's synthetic training data)."""
    feats, truths = [], []
    for _ in range(n_samples):
        if weathering_range is not None:
            weathering = rng.uniform(*weathering_range)
        counts = rng.multinomial(C.SAMPLE_SIZE, field_proportions(rng, paint_range))
        labels = np.repeat(np.arange(len(C.CLASSES)), counts)
        feats.append(make_particles(labels, noise, rng, weathering))
        truths.append(counts / C.SAMPLE_SIZE)
    return feats, np.array(truths)


def paint_share(class_shares):
    """Road-marking paint fraction = white paint + composite."""
    return np.asarray(class_shares)[..., PAINT_IDX].sum(axis=-1)

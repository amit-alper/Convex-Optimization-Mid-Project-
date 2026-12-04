"""Detectors based on the measured length alone (no triangles, no positions).

Sensors measure distance only to neighbors within a radio range R, so a correct distance is at
most about R (plus noise). On the public B-D instances the wrong distances spread from 0 to
about 2R, so a measured length well above R is almost surely wrong. R is not given; it is
estimated from the histogram: correct lengths in a 2-D region have density growing like d up to
R and then stop, so the length density drops most sharply at R (down to the flat level of the
wrong distances, or to zero when there are none, as in type A).

The GNC pipeline's rubber_band.spread (branch feature/localization-solver) estimates R differently,
as the 0.9 quantile of the measured lengths. When the two meet, compare them on the public
instances and keep one.
"""

import numpy as np


RANGE_MARGIN = 0.05      # relative slack above the estimated range before an edge counts as too long


def estimate_range(dist):
    """Estimated radio range: where the smoothed histogram of measured lengths drops the most.

    About sqrt(m) bins (10 to 100), smoothed over 3 bins, with an empty bin appended so a
    histogram that ends at its peak (no wrong distances) puts R at the longest lengths.
    """
    dist = np.asarray(dist, dtype=float)
    bins = int(np.clip(np.sqrt(len(dist)), 10, 100))
    counts, edges = np.histogram(dist, bins=bins)
    smooth = np.convolve(np.append(counts, 0), np.ones(3) / 3, mode="same")
    smooth[-1] = 0.0                                        # the appended bin is empty
    drop = smooth[:-1] - smooth[1:]
    return float(edges[np.argmax(drop) + 1])


def beyond_range(ctx, margin=RANGE_MARGIN):
    """Score in [0, 1] for being longer than the estimated range; nan (no opinion) up to R.

    Rises linearly from 0 at R to 1 at R * (1 + 2 * margin), so lengths just past R (noise) are
    only mildly suspect. A short length is no evidence either way (many wrong distances are
    short), so the detector abstains there instead of voting "correct".
    """
    radius = estimate_range(ctx.dist)
    excess = np.clip((ctx.dist / radius - 1.0) / (2.0 * margin), 0.0, 1.0)
    return np.where(ctx.dist > radius, excess, np.nan)

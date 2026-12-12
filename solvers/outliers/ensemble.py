"""Combine several outlier detectors into one score, a category, and a weight per edge.

    scores = score_edges(EdgeContext(param))            # every registered detector
    scores = score_edges(EdgeContext(param, x=positions), ["triangle_blame", "large_residual"])
    scores.combined        # (m,) in [0, 1], 1 = likely wrong
    scores.categories()    # (m,) TRUSTED / UNCERTAIN / SUSPECT
    scores.weights()       # (m,) in [floor, 1], for a weighted solve

Detectors that return nan for an edge abstain; the combination uses the others. An edge on which
every detector abstains gets 0.5 (no evidence either way).
"""

from dataclasses import dataclass

import numpy as np

from outliers.registry import DEFAULT_WEIGHTS, DETECTORS


TRUSTED, UNCERTAIN, SUSPECT = 0, 1, 2
CATEGORY_NAMES = ("trusted", "uncertain", "suspect")


@dataclass
class EdgeScores:
    names: list          # detector names, one per column of table
    table: np.ndarray    # (m, k) detector scores, nan = abstained
    combined: np.ndarray # (m,) ensemble score in [0, 1]

    def column(self, name):
        return self.table[:, self.names.index(name)]

    def categories(self, trusted_below=0.3, suspect_from=0.7):
        """TRUSTED if combined < trusted_below, SUSPECT if >= suspect_from, else UNCERTAIN."""
        result = np.full(len(self.combined), UNCERTAIN)
        result[self.combined < trusted_below] = TRUSTED
        result[self.combined >= suspect_from] = SUSPECT
        return result

    def weights(self, floor=0.05, power=1.0):
        """Edge weights floor + (1 - floor) * (1 - combined) ** power.

        Suspect edges are down-weighted, never removed: removing them breaks rigidity
        (docs/graph-analysis.md). Raise `power` to punish suspicion harder.
        """
        return floor + (1.0 - floor) * (1.0 - self.combined) ** power


def combine(table, weights, method="mean"):
    """Combine detector columns, ignoring nan entries.

    mean: weighted mean of the detectors that voted.
    max:  the most suspicious vote (one confident detector is enough).
    """
    voted = ~np.isnan(table)
    any_vote = voted.any(axis=1)
    if method == "max":
        result = np.max(np.where(voted, table, -np.inf), axis=1)
    elif method == "mean":
        w = np.where(voted, np.asarray(weights, dtype=float)[None, :], 0.0)
        total = w.sum(axis=1)
        result = np.divide((w * np.nan_to_num(table)).sum(axis=1), total,
                           out=np.zeros(len(table)), where=total > 0)
    else:
        raise ValueError(f"unknown combination method {method!r}")
    return np.where(any_vote, result, 0.5)


def score_edges(ctx, names=None, weights=None, method="mean"):
    """Run the named detectors (default: all registered) and combine them."""
    names = list(DETECTORS if names is None else names)
    unknown = [name for name in names if name not in DETECTORS]
    if unknown:
        raise KeyError(f"unknown detector(s): {', '.join(unknown)}")
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    columns = []
    for name in names:
        column = np.asarray(DETECTORS[name](ctx), dtype=float)
        if column.shape != (ctx.m,):
            raise ValueError(f"detector {name} returned shape {column.shape}, expected ({ctx.m},)")
        columns.append(np.clip(column, 0.0, 1.0))      # clip keeps nan
    table = np.column_stack(columns) if columns else np.zeros((ctx.m, 0))
    combined = combine(table, [weights.get(name, 1.0) for name in names], method)
    return EdgeScores(names, table, combined)


def rank_agreement(a, b):
    """Spearman rank correlation between two score columns over edges where both voted (nan if < 3)."""
    both = ~np.isnan(a) & ~np.isnan(b)
    if both.sum() < 3:
        return np.nan
    ra = np.argsort(np.argsort(a[both])).astype(float)
    rb = np.argsort(np.argsort(b[both])).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])

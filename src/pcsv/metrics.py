"""Discrimination and calibration metrics for speaker verification.

Scores passed to the calibration metrics (``cllr``, ``cllr_min``) are natural-log
likelihood ratios. Discrimination metrics (``eer``, ``min_dcf``) accept any score
where larger means "more likely same speaker".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

_LOG2 = np.log(2.0)


def _split(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError("scores and labels must be 1-D arrays of equal length")
    tar, non = scores[labels], scores[~labels]
    if tar.size == 0 or non.size == 0:
        raise ValueError("need at least one target and one non-target trial")
    return tar, non


def error_rates(scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Miss and false-alarm rates at every distinct threshold.

    Returns ``(thresholds, p_miss, p_fa)`` where a trial is accepted when
    ``score >= threshold``. The first entry accepts everything, the last
    rejects everything.
    """
    tar, non = _split(scores, labels)
    thr = np.unique(np.concatenate([tar, non]))
    thr = np.concatenate([thr, [np.inf]])
    tar_sorted, non_sorted = np.sort(tar), np.sort(non)
    p_miss = np.searchsorted(tar_sorted, thr, side="left") / tar.size
    p_fa = 1.0 - np.searchsorted(non_sorted, thr, side="left") / non.size
    return thr, p_miss, p_fa


def eer(scores, labels) -> float:
    """Equal error rate (fraction, not percent), via the ROC convex hull.

    Uses the ROCCH definition (Brümmer & de Villiers), which matches the
    operating points reachable by a calibrated system and is consistent with
    ``cllr_min``. Because the hull includes the chance line, the result never
    exceeds 0.5.
    """
    _, p_miss, p_fa = error_rates(scores, labels)
    # Lower convex hull of the (p_fa, p_miss) points.
    pts = sorted(set(zip(p_fa.tolist(), p_miss.tolist())))
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    # Each hull segment lies on a line x*w0 + y*w1 = 1, which meets the
    # diagonal x == y at 1 / (w0 + w1). Because the hull is convex, the
    # largest such crossing is the EER. Lines through the origin are skipped.
    best = 0.0
    for (x1, y1), (x2, y2) in zip(hull[:-1], hull[1:]):
        det = x1 * y2 - x2 * y1
        if det == 0.0 or x1 == x2 or y1 == y2:
            continue
        w0 = (y2 - y1) / det
        w1 = (x1 - x2) / det
        if w0 + w1 > 0.0:
            best = max(best, 1.0 / (w0 + w1))
    return float(best)


def min_dcf(scores, labels, p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    """Normalised minimum detection cost."""
    _, p_miss, p_fa = error_rates(scores, labels)
    dcf = c_miss * p_target * p_miss + c_fa * (1.0 - p_target) * p_fa
    norm = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float(dcf.min() / norm)


def cllr(llrs, labels) -> float:
    """Log-likelihood-ratio cost in bits. ``llrs`` are natural-log LRs."""
    tar, non = _split(llrs, labels)
    c_tar = np.mean(np.logaddexp(0.0, -tar))
    c_non = np.mean(np.logaddexp(0.0, non))
    return float((c_tar + c_non) / (2.0 * _LOG2))


def pav_llrs(scores, labels) -> np.ndarray:
    """Optimal monotonic score-to-LLR map via pool-adjacent-violators.

    Tied scores are pooled before PAV so the result does not depend on the
    ordering of ties. Returns natural-log LRs aligned with the input order.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    _split(scores, labels)
    uniq, inv = np.unique(scores, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    k = np.bincount(inv, weights=labels.astype(np.float64))

    # Weighted PAV on block means k/n, non-decreasing in score.
    vals: list[float] = []
    wts: list[float] = []
    sizes: list[int] = []
    for ki, ni in zip(k, n):
        vals.append(ki / ni)
        wts.append(ni)
        sizes.append(1)
        while len(vals) >= 2 and vals[-2] >= vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            s = sizes[-2] + sizes[-1]
            vals[-2:], wts[-2:], sizes[-2:] = [v], [w], [s]
    post = np.repeat(vals, sizes)

    n_tar, n_non = labels.sum(), (~labels).sum()
    prior_logodds = np.log(n_tar / n_non)
    with np.errstate(divide="ignore"):
        logodds = np.log(post) - np.log1p(-post)
    return (logodds - prior_logodds)[inv]


def cllr_min(scores, labels) -> float:
    """Minimum Cllr: Cllr after the optimal monotonic (PAV) calibration."""
    return cllr(pav_llrs(scores, labels), labels)


@dataclass(frozen=True)
class CI:
    value: float
    low: float
    high: float


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    scores: Sequence[float],
    labels: Sequence[bool],
    n_boot: int = 1000,
    alpha: float = 0.05,
    groups: Sequence | None = None,
    seed: int = 0,
) -> CI:
    """Percentile bootstrap confidence interval for a trial-level metric.

    If ``groups`` is given (e.g. the enrolment speaker of each trial), whole
    groups are resampled, which accounts for trials sharing a speaker.
    Resamples lacking either class are redrawn.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    rng = np.random.default_rng(seed)
    value = metric(scores, labels)

    if groups is None:
        index_sets = None
        n_units = scores.size
    else:
        _, g = np.unique(np.asarray(groups), return_inverse=True)
        order = np.argsort(g, kind="stable")
        bounds = np.flatnonzero(np.diff(g[order])) + 1
        index_sets = np.split(order, bounds)
        n_units = len(index_sets)

    stats = np.empty(n_boot)
    i = 0
    while i < n_boot:
        pick = rng.integers(0, n_units, n_units)
        idx = pick if index_sets is None else np.concatenate([index_sets[j] for j in pick])
        lab = labels[idx]
        if lab.all() or not lab.any():
            continue
        stats[i] = metric(scores[idx], lab)
        i += 1
    low, high = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return CI(float(value), float(low), float(high))

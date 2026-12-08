import numpy as np
import pytest

from pcsv.metrics import bootstrap_ci, cllr, cllr_min, eer, error_rates, min_dcf, pav_llrs


def gaussian_trials(n=20_000, d=2.0, seed=0):
    rng = np.random.default_rng(seed)
    tar = rng.normal(d, 1.0, n)
    non = rng.normal(0.0, 1.0, n)
    return np.concatenate([tar, non]), np.r_[np.ones(n, bool), np.zeros(n, bool)]


def test_eer_matches_gaussian_theory():
    # Equal-variance Gaussians separated by d: EER = Phi(-d/2).
    from math import erf, sqrt
    s, y = gaussian_trials()
    expected = 0.5 * (1 + erf((-1.0) / sqrt(2)))
    assert eer(s, y) == pytest.approx(expected, abs=0.005)


def test_eer_extremes():
    assert eer(np.array([1.0, 2.0, -1.0, -2.0]), np.array([1, 1, 0, 0])) == 0.0
    # The convex hull always contains the chance line, so a fully inverted
    # system has ROCCH-EER 0.5, not 1.
    assert eer(np.array([-1.0, -2.0, 1.0, 2.0]), np.array([1, 1, 0, 0])) == pytest.approx(0.5)


def test_eer_with_ties_is_half():
    s = np.zeros(10)
    y = np.r_[np.ones(5, bool), np.zeros(5, bool)]
    assert eer(s, y) == pytest.approx(0.5)


def test_eer_invariant_to_monotonic_transform():
    s, y = gaussian_trials(2000)
    assert eer(s, y) == pytest.approx(eer(np.exp(s), y))


def test_error_rates_endpoints():
    s, y = gaussian_trials(100)
    _, p_miss, p_fa = error_rates(s, y)
    assert (p_miss[0], p_fa[0]) == (0.0, 1.0)
    assert (p_miss[-1], p_fa[-1]) == (1.0, 0.0)


def test_min_dcf_bounds():
    s, y = gaussian_trials(2000)
    v = min_dcf(s, y, p_target=0.01)
    assert 0.0 < v <= 1.0
    assert min_dcf(np.array([2.0, 1.0, -1.0]), np.array([1, 1, 0])) == 0.0


def test_cllr_reference_values():
    y = np.array([1, 0], bool)
    # Uninformative system (LLR = 0 everywhere) costs exactly 1 bit.
    assert cllr(np.zeros(2), y) == pytest.approx(1.0)
    # Hand-computed: LLR +2 for target, -2 for non-target.
    expected = np.log1p(np.exp(-2.0)) / np.log(2.0)
    assert cllr(np.array([2.0, -2.0]), y) == pytest.approx(expected)


def test_cllr_of_true_llrs_is_near_min():
    # For N(d,1) vs N(0,1) the true natural-log LR is d*s - d^2/2.
    d = 2.0
    s, y = gaussian_trials(d=d)
    llr = d * s - d * d / 2
    assert cllr(llr, y) == pytest.approx(cllr_min(s, y), abs=0.01)


def test_cllr_min_le_cllr_and_shift_invariant():
    s, y = gaussian_trials(3000)
    assert cllr_min(s, y) <= cllr(s, y) + 1e-12
    assert cllr_min(s, y) == pytest.approx(cllr_min(3 * s + 7, y))


def test_pav_is_monotone_and_handles_ties():
    s = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
    y = np.array([0, 1, 0, 1, 1], bool)
    llr = pav_llrs(s, y)
    assert llr[0] == llr[1] and llr[2] == llr[3]
    order = np.argsort(s, kind="stable")
    assert np.all(np.diff(llr[order]) >= 0)


def test_perfect_separation_cllr_min_zero():
    s = np.array([3.0, 2.0, -1.0, -2.0])
    y = np.array([1, 1, 0, 0], bool)
    assert cllr_min(s, y) == pytest.approx(0.0)


def test_bootstrap_ci_contains_value_and_grouping_runs():
    s, y = gaussian_trials(500)
    ci = bootstrap_ci(eer, s, y, n_boot=200, seed=1)
    assert ci.low <= ci.value <= ci.high
    groups = np.arange(s.size) % 50
    ci_g = bootstrap_ci(eer, s, y, n_boot=200, groups=groups, seed=1)
    assert ci_g.low <= ci_g.high


def test_input_validation():
    with pytest.raises(ValueError):
        eer(np.array([1.0, 2.0]), np.array([1, 1]))
    with pytest.raises(ValueError):
        cllr(np.array([1.0]), np.array([1, 0]))

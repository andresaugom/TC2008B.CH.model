"""Distribution checks (SIMULATION_SPEC.md, 7.1): density conditions, moments, KS and KDE."""

import numpy as np
import pytest
from scipy import integrate, stats

from electoral.distributions import make_distribution

T = 600.0
CONTINUOUS = {
    "uniform": ({"dist": "uniform", "min": 0, "max": T}, 0, T),
    "normal": ({"dist": "normal", "mean": T / 2, "sd": T / 6}, 0, T),
    "gamma": ({"dist": "gamma", "alpha": 2, "scale_min": 120}, 0, T),
    "beta": ({"dist": "beta", "alpha": 2, "beta": 3, "scale": T}, 0, T),
    "exponential": ({"dist": "exponential", "scale_min": 2.5}, 0, 60),
}


@pytest.mark.parametrize("name", CONTINUOUS)
def test_density_conditions(name):
    spec, lo, hi = CONTINUOUS[name]
    d = make_distribution(spec, lo, hi)
    xs = np.linspace(lo, hi, 4001)
    assert (d.pdf(xs) >= 0).all()  # f >= 0
    assert integrate.quad(lambda x: float(d.pdf(x)), lo, hi, limit=200)[0] == pytest.approx(
        1, abs=1e-6
    )
    assert d.pdf(hi + 1) == 0 and d.pdf(lo - 1) == 0


@pytest.mark.parametrize("name", CONTINUOUS)
def test_sample_moments_match_truncated_formulas(name):
    spec, lo, hi = CONTINUOUS[name]
    d = make_distribution(spec, lo, hi)
    x = d.sample(np.random.default_rng(1), 200_000)
    assert x.min() >= lo and x.max() <= hi
    assert x.mean() == pytest.approx(d.mean(), rel=0.01)
    assert x.var() == pytest.approx(d.var(), rel=0.02)


def test_uniform_moments_are_the_class_formulas():
    d = make_distribution({"dist": "uniform", "min": 3, "max": 9})
    assert d.mean() == pytest.approx((3 + 9) / 2)
    assert d.var() == pytest.approx((9 - 3) ** 2 / 12)


def test_truncation_changes_the_moments():
    full = make_distribution({"dist": "gamma", "alpha": 2, "scale_min": 120})
    cut = make_distribution({"dist": "gamma", "alpha": 2, "scale_min": 120}, 0, T)
    assert cut.mean() < full.mean() == pytest.approx(240, rel=1e-6)


@pytest.mark.parametrize("name", CONTINUOUS)
def test_ks_and_kde_close_to_theory(name):
    spec, lo, hi = CONTINUOUS[name]
    d = make_distribution(spec, lo, hi)
    x = d.sample(np.random.default_rng(2), 5000)
    assert stats.kstest(x, d.cdf).pvalue > 0.01
    kde = stats.gaussian_kde(x)
    grid = np.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 50)
    # compare in relative-to-peak terms: KDE bias is largest near truncation edges, so stay inside
    assert np.max(np.abs(kde(grid) - d.pdf(grid))) < 0.15 * d.pdf(grid).max()


def test_uniform_int_is_the_baseline_randint():
    d = make_distribution({"dist": "uniform_int", "min": 2, "max": 7})
    assert d.pdf(np.arange(2, 8)).sum() == pytest.approx(1)
    assert d.pdf(1) == 0 and d.pdf(2.5) == 0
    assert d.mean() == 4.5 and d.var() == pytest.approx(35 / 12)
    x = d.sample(np.random.default_rng(3), 50_000)
    assert set(np.unique(x)) == set(range(2, 8))
    assert x.mean() == pytest.approx(4.5, abs=0.05)


@pytest.mark.parametrize(
    "spec",
    [
        {"dist": "nope"},
        {"dist": "gamma", "alpha": -1, "scale_min": 1},
        {"dist": "uniform", "min": 5, "max": 1},
        {"dist": "uniform_int", "min": 1.5, "max": 3},
        {"dist": "normal", "mean": 0},
        {"alpha": 1},
    ],
)
def test_bad_specs_rejected(spec):
    with pytest.raises(ValueError):
        make_distribution(spec)


def test_lognormal_and_categorical():
    import numpy as np
    from scipy import stats

    from electoral.distributions import Categorical, make_distribution

    d = make_distribution({"dist": "lognormal", "median_min": 8, "sigma": 0.6}, lo=0.0)
    x = d.sample(np.random.default_rng(1), 20000)
    assert abs(np.median(x) - 8) < 0.2
    assert abs(d.mean() - 8 * np.exp(0.18)) < 0.05  # mean = median * exp(sigma^2 / 2)
    assert stats.kstest(x, stats.lognorm(0.6, scale=8).cdf).pvalue > 0.01
    with pytest.raises(ValueError):
        make_distribution({"dist": "lognormal", "median_min": 8, "sigma": 0})
    c = Categorical([0.5, 0.3, 0.2])
    y = c.sample(np.random.default_rng(2), 20000)
    assert abs((y == 1).mean() - 0.3) < 0.02
    assert abs(c.pdf(np.arange(3)).sum() - 1) < 1e-12 and abs(c.mean() - 0.7) < 1e-12
    with pytest.raises(ValueError):
        Categorical([0.5, 0.6])

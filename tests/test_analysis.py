import numpy as np

from electoral import ElectionModel, scenario_config
from electoral.analysis import (
    histogram,
    kde,
    paired_difference,
    sample_distributions,
    significant,
)


def test_paired_difference_recovers_shift_and_covers():
    rng = np.random.default_rng(0)
    covered = 0
    trials = 400
    for _ in range(trials):
        base = rng.normal(100, 20, 30)
        treated = base + 5 + rng.normal(0, 3, 30)
        lo, hi = paired_difference(treated, base)["ci95"]
        covered += lo <= 5 <= hi
    assert 0.92 <= covered / trials <= 0.98
    d = paired_difference(np.arange(30) + 2.0, np.arange(30))
    assert d["excludes_zero"] and abs(d["mean"] - 2) < 1e-12
    assert significant(d, 10.0) and not significant(d, 1000.0)


def test_identical_arms_give_exactly_zero():
    x = np.random.default_rng(1).random(10)
    d = paired_difference(x, x)
    assert d["mean"] == 0 and d["ci95"] == [0.0, 0.0] and not d["excludes_zero"]


def test_kde_integrates_to_one_and_histogram_counts_sum():
    x = np.random.default_rng(2).gamma(3, 5, 500)
    k = kde(x)
    assert abs(np.trapezoid(k["y"], k["x"]) - 1) < 0.02
    h = histogram(x, 15)
    assert sum(h["counts"]) == len(x) and len(h["bins"]) == 16


def test_sample_distributions_from_a_run():
    m = ElectionModel(scenario_config("S3_opening_rush"), seed=1)
    m.run_to_end()
    s = sample_distributions(m)
    assert len(s["patience"]) == m.config.n_voters
    assert len(s["service_verif"]) > 50 and (s["service_verif"] >= 1).all()

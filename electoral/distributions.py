"""Probability distributions used by the model, behind one small interface.

Each distribution knows its density (``pdf``; a mass function for discrete ones), a sampler, its
moments and its support, so the same object drives the simulation and the unit tests that check
the two density conditions (f >= 0, integral of f = 1) and the moments.

Continuous distributions may be truncated to ``[lo, hi]``. Truncation is exact: sampling inverts
the CDF between ``cdf(lo)`` and ``cdf(hi)``, the density is renormalised, and the moments are
those of the truncated density (they differ from the untruncated formulas).

All values are in minutes; the model converts to seconds where needed.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import integrate, stats

KINDS = ("uniform", "uniform_int", "normal", "gamma", "beta", "exponential", "lognormal")


class Distribution:
    discrete = False
    lo: float
    hi: float

    def pdf(self, x):
        raise NotImplementedError

    def sample(self, rng: np.random.Generator, size=None):
        raise NotImplementedError

    def mean(self) -> float:
        raise NotImplementedError

    def var(self) -> float:
        raise NotImplementedError

    def cdf(self, x):
        raise NotImplementedError


@dataclass(frozen=True)
class UniformInt(Distribution):
    """Discrete uniform on {low, ..., high}, the baseline's ``randint``."""

    low: int
    high: int
    discrete = True

    @property
    def lo(self):
        return self.low

    @property
    def hi(self):
        return self.high

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        inside = (x >= self.low) & (x <= self.high) & (x == np.floor(x))
        return np.where(inside, 1.0 / (self.high - self.low + 1), 0.0)

    def cdf(self, x):
        k = np.clip(np.floor(np.asarray(x, dtype=float)), self.low - 1, self.high)
        return (k - self.low + 1) / (self.high - self.low + 1)

    def sample(self, rng, size=None):
        return rng.integers(self.low, self.high + 1, size=size)

    def mean(self):
        return (self.low + self.high) / 2

    def var(self):
        return ((self.high - self.low + 1) ** 2 - 1) / 12


class Continuous(Distribution):
    """A scipy frozen distribution truncated to [lo, hi]."""

    def __init__(self, frozen, lo=-math.inf, hi=math.inf, name=""):
        self.frozen, self.name = frozen, name
        sup_lo, sup_hi = frozen.support()
        self.lo, self.hi = max(lo, sup_lo), min(hi, sup_hi)
        self._c_lo, self._c_hi = float(frozen.cdf(self.lo)), float(frozen.cdf(self.hi))
        self._mass = self._c_hi - self._c_lo
        if not self._mass > 0:
            raise ValueError(f"{name}: no probability mass inside [{lo}, {hi}]")
        self._moments = None

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        inside = (x >= self.lo) & (x <= self.hi)
        return np.where(inside, self.frozen.pdf(x) / self._mass, 0.0)

    def cdf(self, x):
        x = np.clip(np.asarray(x, dtype=float), self.lo, self.hi)
        return (self.frozen.cdf(x) - self._c_lo) / self._mass

    def sample(self, rng, size=None):
        u = rng.uniform(self._c_lo, self._c_hi, size=size)
        x = self.frozen.ppf(u)
        return np.clip(x, self.lo, self.hi)

    def _compute_moments(self):
        if self._moments is None:
            f = lambda x: float(self.pdf(x))  # noqa: E731
            lo = self.lo if math.isfinite(self.lo) else float(self.frozen.ppf(1e-12))
            hi = self.hi if math.isfinite(self.hi) else float(self.frozen.ppf(1 - 1e-12))
            m1 = integrate.quad(lambda x: x * f(x), lo, hi, limit=200)[0]
            m2 = integrate.quad(lambda x: (x - m1) ** 2 * f(x), lo, hi, limit=200)[0]
            self._moments = (m1, m2)
        return self._moments

    def mean(self):
        return self._compute_moments()[0]

    def var(self):
        return self._compute_moments()[1]


def _require(spec: dict, kind: str, *keys: str):
    missing = [k for k in keys if k not in spec]
    if missing:
        raise ValueError(f"{kind} distribution needs {missing}")
    for k in keys:
        if not isinstance(spec[k], (int, float)) or isinstance(spec[k], bool):
            raise ValueError(f"{kind}.{k} must be a number")


def make_distribution(spec: dict, lo: float = -math.inf, hi: float = math.inf) -> Distribution:
    """Build a distribution from a config dict such as ``{"dist": "gamma", "alpha": 2, ...}``.

    ======================  =====================================================
    ``uniform_int``         ``min``, ``max``: discrete uniform on {min..max}
    ``uniform``             ``min``, ``max``: continuous Uniform(a, b)
    ``normal``              ``mean``, ``sd``: Normal(mu, sigma^2), truncated
    ``gamma``               ``alpha``, ``scale_min``: Gamma(alpha, scale = 1/beta)
    ``beta``                ``alpha``, ``beta``, optional ``scale`` (support length)
    ``exponential``         ``scale_min`` (mean): hook for Poisson arrivals/service
    ``lognormal``           ``median_min``, ``sigma``: log X ~ Normal(log median, sigma^2)
    ======================  =====================================================

    ``lo``/``hi`` truncate continuous distributions (rejected for ``uniform_int``).
    """
    if not isinstance(spec, dict) or "dist" not in spec:
        raise ValueError("a distribution spec needs a 'dist' key")
    kind = spec["dist"]
    if kind not in KINDS:
        raise ValueError(f"unknown distribution {kind!r}; choose from {list(KINDS)}")
    if kind == "uniform_int":
        _require(spec, kind, "min", "max")
        a, b = spec["min"], spec["max"]
        if a != int(a) or b != int(b) or not 0 <= a <= b:
            raise ValueError("uniform_int needs integers 0 <= min <= max")
        return UniformInt(int(a), int(b))
    if kind == "uniform":
        _require(spec, kind, "min", "max")
        a, b = spec["min"], spec["max"]
        if not a < b:
            raise ValueError("uniform needs min < max")
        return Continuous(stats.uniform(a, b - a), lo, hi, kind)
    if kind == "normal":
        _require(spec, kind, "mean", "sd")
        if spec["sd"] <= 0:
            raise ValueError("normal needs sd > 0")
        return Continuous(stats.norm(spec["mean"], spec["sd"]), lo, hi, kind)
    if kind == "gamma":
        _require(spec, kind, "alpha", "scale_min")
        if spec["alpha"] <= 0 or spec["scale_min"] <= 0:
            raise ValueError("gamma needs alpha > 0 and scale_min > 0")
        return Continuous(stats.gamma(spec["alpha"], scale=spec["scale_min"]), lo, hi, kind)
    if kind == "beta":
        _require(spec, kind, "alpha", "beta")
        scale = spec.get("scale", 1.0)
        if spec["alpha"] <= 0 or spec["beta"] <= 0 or scale <= 0:
            raise ValueError("beta needs alpha, beta, scale > 0")
        return Continuous(stats.beta(spec["alpha"], spec["beta"], scale=scale), lo, hi, kind)
    if kind == "lognormal":
        _require(spec, kind, "median_min", "sigma")
        if spec["median_min"] <= 0 or spec["sigma"] <= 0:
            raise ValueError("lognormal needs median_min > 0 and sigma > 0")
        frozen = stats.lognorm(spec["sigma"], scale=spec["median_min"])
        return Continuous(frozen, lo, hi, kind)
    _require(spec, kind, "scale_min")
    if spec["scale_min"] <= 0:
        raise ValueError("exponential needs scale_min > 0")
    return Continuous(stats.expon(scale=spec["scale_min"]), lo, hi, kind)


class Categorical:
    """Finite categorical distribution on {0..k-1} (the vote of a multi-party election)."""

    discrete = True

    def __init__(self, probs):
        p = np.asarray(probs, dtype=float)
        if (
            p.ndim != 1
            or len(p) < 2
            or (p < 0).any()
            or not math.isclose(p.sum(), 1.0, abs_tol=1e-9)
        ):
            raise ValueError("categorical needs >= 2 non-negative probabilities summing to 1")
        self.probs = p
        self.lo, self.hi = 0, len(p) - 1

    def pdf(self, x):  # probability mass function
        x = np.asarray(x)
        ok = (x >= 0) & (x <= self.hi) & (x == np.floor(x))
        return np.where(ok, self.probs[np.clip(x.astype(int), 0, self.hi)], 0.0)

    def cdf(self, x):
        return np.cumsum(self.probs)[np.clip(np.floor(x).astype(int), 0, self.hi)]

    def sample(self, rng, size=None):
        return rng.choice(len(self.probs), size=size, p=self.probs)

    def mean(self):
        return float((np.arange(len(self.probs)) * self.probs).sum())

    def var(self):
        k = np.arange(len(self.probs))
        return float(((k - self.mean()) ** 2 * self.probs).sum())

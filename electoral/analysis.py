"""Analysis helpers (specs/05): kernel density, histograms, paired differences, run summaries.

numpy/scipy only, so the API can serve the in-app statistics window without matplotlib.
"""

import math

import numpy as np
from scipy import stats

T95 = 0.975


def kde(values, points: int = 100, bw: float | None = None) -> dict:
    """Gaussian kernel density estimate on a grid (Silverman's rule unless ``bw`` is given)."""
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or x.std() == 0:
        return {"x": [], "y": []}
    h = bw or 0.9 * min(x.std(ddof=1), stats.iqr(x) / 1.34 or x.std(ddof=1)) * len(x) ** -0.2
    h = max(h, 1e-9)
    grid = np.linspace(x.min() - 3 * h, x.max() + 3 * h, points)
    y = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (
        len(x) * h * math.sqrt(2 * math.pi)
    )
    return {"x": grid.tolist(), "y": y.tolist()}


def histogram(values, bins: int = 20) -> dict:
    """Counts per bin; the counts sum to the sample size."""
    x = np.asarray(values, dtype=float)
    counts, edges = np.histogram(x, bins=bins)
    return {"bins": edges.tolist(), "counts": counts.tolist()}


def paired_difference(treated, control, alpha: float = 0.05) -> dict:
    """Mean paired difference (treated - control) with a t interval. Pairs share a seed."""
    d = np.asarray(treated, dtype=float) - np.asarray(control, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return {"n": n, "mean": mean, "se": None, "ci95": [None, None], "excludes_zero": False}
    se = float(d.std(ddof=1) / math.sqrt(n))
    if se == 0:
        return {"n": n, "mean": mean, "se": 0.0, "ci95": [mean, mean], "excludes_zero": mean != 0}
    half = float(stats.t.ppf(1 - alpha / 2, n - 1)) * se
    lo, hi = mean - half, mean + half
    return {"n": n, "mean": mean, "se": se, "ci95": [lo, hi], "excludes_zero": lo > 0 or hi < 0}


def significant(diff: dict, full_mean: float, min_rel: float = 0.05) -> bool:
    """specs/02 section 8: interval excludes zero and the effect is >= 5% of the full mean."""
    return bool(
        diff["excludes_zero"] and full_mean and abs(diff["mean"]) >= min_rel * abs(full_mean)
    )


def sample_distributions(model) -> dict:
    """Empirical samples of the run so far, for the statistics window and the figures."""
    vs = model.voters
    arr = sorted(v.t["arrival"] for v in vs if "arrival" in v.t)
    out = {
        "arrival_gap": np.diff(arr).astype(float) if len(arr) > 1 else np.array([]),
        "time_in_station": np.array(
            [v.time_in_station for v in vs if v.time_in_station is not None], float
        ),
        "wait": np.array(
            [
                (v.t["verif_start"] - v.t["arrival"])
                for v in vs
                if "verif_start" in v.t and "arrival" in v.t
            ],
            float,
        ),
        "patience": np.array([v.patience_s for v in vs], float),
    }
    for key, a, b in (
        ("service_verif", "verif_start", "verif_end"),
        ("service_booth", "booth_start", "booth_end"),
        ("service_urn", "urn_start", "urn_end"),
    ):
        out[key] = np.array([v.t[b] - v.t[a] for v in vs if a in v.t and b in v.t], float)
    return out


def theoretical(name: str, x, cfg) -> dict | None:
    """The model's own density for a sampled quantity (seconds), or None when there is none."""
    x = np.asarray(x, dtype=float)
    grid = np.linspace(max(0.0, x.min() * 0.9), x.max() * 1.1 + 1, 100)
    if name == "arrival_gap":
        mean = float(x.mean())
        return {
            "name": "exponential (fitted mean)",
            "params": {"mean_s": mean},
            "x": grid.tolist(),
            "y": stats.expon(scale=mean).pdf(grid).tolist(),
        }
    if name == "patience":
        return {
            "name": "gamma",
            "params": {"shape": 3.0, "mean_s": 1500.0},
            "x": grid.tolist(),
            "y": stats.gamma(3.0, scale=500.0).pdf(grid).tolist(),
        }
    key = {"service_verif": "verifiers", "service_booth": "booths", "service_urn": "urn"}.get(name)
    if key:
        dist, unit = cfg.service_distribution(key)
        spec = cfg.resources[key]["service"]
        return {
            "name": spec["dist"],
            "params": {k: v for k, v in spec.items() if k not in ("dist", "unit")},
            "x": grid.tolist(),
            "y": (dist.pdf(grid / unit) / unit).tolist(),
        }
    return None

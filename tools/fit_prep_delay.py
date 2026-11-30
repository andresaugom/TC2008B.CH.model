"""Fit the PREP delay (capture minus reception) of a district's casillas (specs/03 section 3).

Lognormal vs gamma by maximum likelihood, compared by AIC; writes ``data/prep_delay_fit.json`` and a
Q-Q plot when matplotlib is available. Input: a CSV with two timestamp columns (see
``data/prep_columns.json``); delays are in minutes.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent


def fit(delays_min) -> dict:
    x = np.asarray(delays_min, dtype=float)
    x = x[x > 0]
    if len(x) < 30:
        raise ValueError("need at least 30 positive delays to fit")
    s, _, scale = stats.lognorm.fit(x, floc=0)
    ll_ln = float(stats.lognorm.logpdf(x, s, 0, scale).sum())
    a, _, g_scale = stats.gamma.fit(x, floc=0)
    ll_g = float(stats.gamma.logpdf(x, a, 0, g_scale).sum())
    aic_ln, aic_g = 2 * 2 - 2 * ll_ln, 2 * 2 - 2 * ll_g
    best = "lognormal" if aic_ln <= aic_g else "gamma"
    return {
        "n": int(len(x)),
        "unit": "min",
        "lognormal": {"median_min": float(scale), "sigma": float(s), "aic": aic_ln},
        "gamma": {"shape": float(a), "scale_min": float(g_scale), "aic": aic_g},
        "best": best,
        "median_min": float(np.median(x)),
        "p90_min": float(np.percentile(x, 90)),
    }


def qq_plot(delays_min, result: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.sort(np.asarray(delays_min, dtype=float))
    q = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    ln = result["lognormal"]
    theo = stats.lognorm.ppf(q, ln["sigma"], 0, ln["median_min"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(theo, x, ".", ms=3)
    ax.plot([0, x.max()], [0, x.max()], "k--", lw=0.8)
    ax.set_xlabel("lognormal quantile (min)")
    ax.set_ylabel("observed (min)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def delays_from_csv(path, columns: dict) -> list[float]:
    t = columns["timestamps"]
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                a = datetime.fromisoformat(row[t["acta_reception"]])
                b = datetime.fromisoformat(row[t["published"]])
            except (KeyError, ValueError):
                continue
            out.append((b - a).total_seconds() / 60)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--columns", default=str(HERE / "data" / "prep_columns.json"))
    p.add_argument("--out", default=str(HERE / "data" / "prep_delay_fit.json"))
    a = p.parse_args(argv)
    columns = json.loads(Path(a.columns).read_text())
    delays = delays_from_csv(a.csv, columns)
    try:
        res = fit(delays)
    except ValueError as e:
        print(f"error: {e}; the spec 04 placeholders stay", file=sys.stderr)
        return 1
    Path(a.out).write_text(json.dumps(res, indent=2))
    try:
        qq_plot([d for d in delays if d > 0], res, Path(a.out).with_suffix(".png"))
    except ImportError:
        pass
    print(f"wrote {a.out} (best: {res['best']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Matplotlib figures of specs/05 section 3 (analysis extra). Colorblind-safe, labeled axes."""

import json
from pathlib import Path

import numpy as np

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    return plt


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    fig.savefig(out / f"{name}.svg")
    fig.clf()


def queue_series(models, out: Path):
    """F1: queue length per stage, mean over replications with a 5-95% band."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for c, stage in zip(COLORS[:3], ("verification", "booth", "urn"), strict=True):
        n = min(len(m.series) for m in models)
        y = np.array([[p[f"queue_{stage}"] for p in m.series[:n]] for m in models], float)
        t = np.array([p["t"] for p in models[0].series[:n]]) / 3600
        ax.plot(t, y.mean(0), color=c, label=stage)
        ax.fill_between(t, np.percentile(y, 5, 0), np.percentile(y, 95, 0), color=c, alpha=0.15)
    ax.set_xlabel("hours since opening")
    ax.set_ylabel("voters in queue")
    ax.legend(frameon=False)
    _save(fig, out, "F1_queue_series")


def distributions(model, out: Path):
    """F2, F3, F4: histogram + KDE + the model's density."""
    from .analysis import kde, sample_distributions, theoretical

    plt = _plt()
    samples = sample_distributions(model)
    for fig_name, names in (
        ("F2_wait_distribution", ["wait", "time_in_station"]),
        ("F3_arrival_process", ["arrival_gap"]),
        ("F4_service_times", ["service_verif", "service_booth", "service_urn"]),
    ):
        fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.2), squeeze=False)
        for ax, name in zip(axes[0], names, strict=True):
            x = samples[name]
            if len(x) < 5:
                continue
            ax.hist(x / 60, bins=25, density=True, color=COLORS[5], alpha=0.5, label="histogram")
            k = kde(x)
            ax.plot(np.array(k["x"]) / 60, np.array(k["y"]) * 60, color=COLORS[0], label="KDE")
            th = theoretical(name, x, model.config)
            if th:
                ax.plot(
                    np.array(th["x"]) / 60,
                    np.array(th["y"]) * 60,
                    "--",
                    color=COLORS[4],
                    label=th["name"],
                )
            ax.set_title(name)
            ax.set_xlabel("minutes")
            ax.set_ylabel("density")
            ax.legend(frameon=False, fontsize=7)
        _save(fig, out, fig_name)


def ablation(table: dict, out: Path, name: str, title: str):
    """F7 / F9: paired mean differences with 95% intervals, per outcome."""
    plt = _plt()
    outcomes = table["outcomes"]
    fig, axes = plt.subplots(1, len(outcomes), figsize=(2.8 * len(outcomes), 3.4), sharey=True)
    names = list(table["switches"])
    for ax, o in zip(np.atleast_1d(axes), outcomes, strict=True):
        for i, n in enumerate(names):
            d = table["switches"][n]["outcomes"][o]
            lo, hi = d["ci95"]
            c = COLORS[4] if d["significant"] else COLORS[0]
            ax.errorbar(d["mean"], i, xerr=[[d["mean"] - lo], [hi - d["mean"]]], fmt="o", color=c)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yticks(range(len(names)), names)
        ax.set_title(o, fontsize=8)
        ax.set_xlabel("off minus full")
    fig.suptitle(title, fontsize=10)
    _save(fig, out, name)


def policies(res: dict, out: Path):
    """F8: return rate and abandonment under each earthquake policy."""
    plt = _plt()
    names = list(res["policies"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, o in zip(axes, ("return_rate", "abandoned_earthquake", "voted_count"), strict=True):
        m = [res["policies"][n][o]["mean"] if res["policies"][n][o] else np.nan for n in names]
        ci = [
            res["policies"][n][o]["ci95"] if res["policies"][n][o] else [np.nan] * 2 for n in names
        ]
        err = [[m[i] - ci[i][0] for i in range(len(m))], [ci[i][1] - m[i] for i in range(len(m))]]
        ax.bar(range(len(names)), m, yerr=err, color=COLORS[0], capsize=3)
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
        ax.set_title(o)
    _save(fig, out, "F8_earthquake_policies")


def tornado(res: dict, out: Path, outcome="time_in_station_all_mean_s"):
    """F12: change of one outcome when each placeholder moves by +-pct."""
    plt = _plt()
    rows = []
    for name, e in res["params"].items():
        lo, hi = e["low"][outcome]["mean"], e["high"][outcome]["mean"]
        rows.append((max(abs(lo), abs(hi)), name, lo, hi))
    rows.sort()
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(rows) + 1.5))
    for i, (_, _name, lo, hi) in enumerate(rows):
        ax.barh(i, lo, color=COLORS[5])
        ax.barh(i, hi, color=COLORS[4])
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel(f"change in {outcome} (blue: -{res['pct']}%, orange: +{res['pct']}%)")
    _save(fig, out, "F12_sensitivity_tornado")


def utilization(rows_by_scenario: dict, out: Path):
    """F5: utilization per resource with 95% CI."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    res = ("utilization_verification", "utilization_booth", "utilization_urn")
    w = 0.8 / len(rows_by_scenario)
    for j, (sc, rows) in enumerate(rows_by_scenario.items()):
        for i, r in enumerate(res):
            x = np.array([row[r] for row in rows])
            half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            ax.bar(
                i + j * w,
                x.mean(),
                w,
                yerr=half,
                color=COLORS[j],
                capsize=2,
                label=sc if i == 0 else None,
            )
    ax.set_xticks(np.arange(3) + 0.4 - w / 2, ["verification", "booth", "urn"])
    ax.set_ylabel("utilization")
    ax.legend(frameon=False)
    _save(fig, out, "F5_utilization")


def convergence(rows: list[dict], p_true: float, out: Path):
    """F10: running p-hat of the replications and the CLT check of the replication means."""
    plt = _plt()
    x = np.array([r["p_hat"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    run = np.cumsum(x) / np.arange(1, len(x) + 1)
    axes[0].plot(range(1, len(x) + 1), run, color=COLORS[0])
    axes[0].axhline(p_true, color=COLORS[4], ls="--", label="true p")
    axes[0].set_xlabel("replications")
    axes[0].set_ylabel("running mean of p-hat")
    axes[0].legend(frameon=False)
    axes[1].hist(x, bins=12, density=True, color=COLORS[5])
    axes[1].set_xlabel("p-hat of one replication")
    _save(fig, out, "F10_convergence")


def load(path: Path):
    return json.loads(Path(path).read_text())

"""Scenarios and Monte Carlo replication (SIMULATION_SPEC.md, 7.2 and 7.5).

uv run python -m electoral.experiments S3_opening_rush --reps 30
uv run python -m electoral.experiments --sweep S1_flat_day --reps 20
"""

import argparse
import json
import math
import sys

import numpy as np

from .config import FEATURE_SECTIONS, Config
from .metrics import metrics
from .model import ElectionModel

BASELINE_URN = {"service": {"dist": "uniform_int", "min": 4, "max": 10, "unit": "min"}}

SCENARIOS: dict[str, dict] = {
    # Regression against the teacher's core code: inter-arrival uniform {1..4} min, urn 4-10 min
    "S0_baseline": {
        "arrivals": {"mode": "interarrival", "dist": "uniform_int"},
        "resources": {"urn": BASELINE_URN},
    },
    "S1_flat_day": {"arrivals": {"mode": "instants", "dist": "uniform"}},
    "S2_midday_peak": {"arrivals": {"mode": "instants", "dist": "normal"}},
    "S3_opening_rush": {"arrivals": {"mode": "instants", "dist": "gamma"}},
    "S4_beta_profile": {"arrivals": {"mode": "instants", "dist": "beta"}},
    # The teacher's earthquake extension on top of the default day (about one run in two)
    "S6_earthquake": {"p_earthquake_per_minute": 0.001},
}

# Everything of specs/01 on: officials with absences, per-desk lanes, adaptive staffing and the
# autonomous voter rules. S7_demo is the same day, smaller, for the live demo.
_S7 = {
    "arrivals": {"mode": "instants", "dist": "gamma"},
    "communication": {"enabled": True},
    "post_vote": {"enabled": True},
    "officials": {"enabled": True},
    "staffing": {"adaptive": True, "min_open_desks": 2, "urn_requires_presidente": True},
    "random_events": {
        "absence": {"enabled": True},
        "list_stall": {"rate_per_h": 0.2},
        "booth": {"rate_per_h": 0.3},
        "surge": {"rate_per_h": 0.2},
    },
    "earthquake_response": {"return_model": "utility", "resume_policy": "continue_stage"},
    "p_earthquake_per_minute": 0.001,
    "agents": {
        "decision_model": "utility",
        "queue_discipline": "per_desk",
        "renege": True,
        "courtesy": {"enabled": True},
        "jockey": {"enabled": True},
        "retry": {"enabled": True},
        "notice_board": {"enabled": True},
    },
}
SCENARIOS["S7_full"] = {**_S7, "n_voters": 150}
# Deterministic demo: earthquake at minute 120 (queues are fullest then), a surge at 60,
# a list stall at 90 and one absent official
SCENARIOS["S7_demo"] = {
    **_S7,
    "n_voters": 160,
    "p_earthquake_per_minute": 0.0,
    "earthquake_at_min": 120,
    "scheduled_events": [
        {"at_min": 60, "event": "surge", "params": {"size": 14}},
        {"at_min": 90, "event": "list_stall", "params": {"duration_s": 480}},
    ],
    "officials": {
        "enabled": True,
        "force_absent": ["escrutador_1"],
        "p_late": 0.0,
        "setup": {"p_slow": 0.0},
    },
    "random_events": {
        "absence": {"enabled": True},
        "list_stall": {"rate_per_h": 0.0},
        "booth": {"rate_per_h": 0.0},
        "surge": {"rate_per_h": 0.0},
    },
}


def _deep_update(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = (
            _deep_update(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
        )
    return out


def scenario_config(
    name: str | None = None,
    overrides: dict | None = None,
    profile: str | None = None,
    profile_dir=None,
) -> Config:
    """Scenario dict (or defaults), then a calibration profile, then ``overrides``, key by key.

    ``S8_calibrated`` is ``S7_full`` plus the profile ``data/profiles/calibrated.json`` (it exists
    only once a human has built that profile); ``profile=<id>`` applies any profile on top of the
    chosen scenario (``S7_full`` when none is named).
    """
    from .profiles import CALIBRATED_ID, has_calibrated, profile_config

    if name == "S8_calibrated":
        if not has_calibrated(profile_dir) and profile is None:
            raise ValueError("S8_calibrated needs a profile: data/profiles/calibrated.json")
        profile = profile or CALIBRATED_ID
        name = "S7_full"
    if name is not None and name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    if profile is not None and name is None:
        name = "S7_full"
    prof_cfg = profile_config(profile, profile_dir) if profile is not None else {}
    merged = {**(SCENARIOS[name] if name else {}), **prof_cfg, **(overrides or {})}
    if name and overrides:
        for k in ("arrivals", "resources"):
            if k in SCENARIOS[name] and k in (overrides or {}):
                merged[k] = {**SCENARIOS[name][k], **overrides[k]}
        for k in FEATURE_SECTIONS:
            if k in SCENARIOS[name] and k in overrides:
                merged[k] = _deep_update(SCENARIOS[name][k], overrides[k])
    return Config.from_dict(merged)


def flatten(m: dict) -> dict[str, float]:
    """The scalar metrics worth aggregating over replications."""
    out = {
        "time_in_station_voted_mean_s": m["time_in_station_s"]["voted"]["mean"],
        "time_in_station_all_mean_s": m["time_in_station_s"]["all"]["mean"],
        "time_in_station_voted_p90_s": m["time_in_station_s"]["voted"]["p90"],
        "rate_voted": m["outcome_rates"]["voted"],
        "rate_abandoned": m["outcome_rates"]["abandoned"],
        "rate_invalid_document": m["outcome_rates"]["invalid_document"],
        "overrun_s": m["overrun_s"],
        "voted_per_hour": m["throughput"]["voted_per_hour"],
        "collision_groups": m["collisions"]["groups"],
        "p_hat": m["result"]["p_hat"],
    }
    for s in ("verification", "booth", "urn"):
        out[f"wait_{s}_mean_s"] = m["wait_s"][s]["mean"]
        out[f"queue_{s}_max"] = m["queues"][s]["max"]
        out[f"queue_{s}_mean"] = m["queues"][s]["mean"]
        out[f"utilization_{s}"] = m["utilization"][s]
    return {k: v for k, v in out.items() if v is not None}


def run_replications(config: Config, reps: int = 30, seed: int = 0) -> dict:
    """R independent runs; mean and normal-approximation 95% interval for every metric."""
    if reps < 2:
        raise ValueError("need at least 2 replications for an interval")
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(reps)]
    rows = []
    for s in seeds:
        model = ElectionModel(config, seed=s)
        model.run_to_end()
        rows.append(flatten(metrics(model)))
    out = {}
    for key in rows[0]:
        x = np.array([r[key] for r in rows if key in r], dtype=float)
        half = 1.96 * x.std(ddof=1) / math.sqrt(len(x))
        out[key] = {
            "mean": float(x.mean()),
            "ci95": [float(x.mean() - half), float(x.mean() + half)],
            "n": len(x),
        }
    return {"reps": reps, "seed": seed, "metrics": out}


def capacity_sweep(
    base: Config, verifiers=range(1, 6), booths=range(1, 5), reps=20, seed=0
) -> list:
    """S5: smallest staffing without overrun (mean overrun CI upper bound under one minute)."""
    rows = []
    for v in verifiers:
        for b in booths:
            cfg = Config.from_dict(
                {**base.to_dict(), "resources": {"verifiers": {"count": v}, "booths": {"count": b}}}
            )
            m = run_replications(cfg, reps, seed)["metrics"]
            rows.append(
                {
                    "verifiers": v,
                    "booths": b,
                    "overrun_s": m["overrun_s"],
                    "time_in_station_all_mean_s": m["time_in_station_all_mean_s"],
                }
            )
    return rows


COMMANDS = (
    "replicate",
    "ablate",
    "sweep",
    "sensitivity",
    "policies",
    "figures",
    "register",
    "final",
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        return legacy_main(argv)
    p = argparse.ArgumentParser(prog="electoral.experiments")
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--scenario", default="S7_full", choices=sorted(SCENARIOS))
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--events", choices=("all",), help="ablate: the random-event switches")
    p.add_argument("--features", choices=("all",), help="ablate: the agent-feature switches")
    p.add_argument("--pct", type=int, default=25)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default="results/final")
    a = p.parse_args(argv)
    from pathlib import Path

    from . import study

    out = Path(a.out)
    if a.command == "register":
        from .register import markdown

        path = Path("docs/distributions.md")
        path.parent.mkdir(exist_ok=True)
        path.write_text(markdown())
        print(f"wrote {path}")
    elif a.command == "replicate":
        rows = study.run_arm(
            study.make_config(a.scenario), study.seeds_for(a.reps, a.seed), a.workers
        )
        study.write_json(
            {"scenario": a.scenario, "metrics": study.summarize(rows), "rows": rows},
            out / f"replicate_{a.scenario}.json",
        )
    elif a.command == "ablate":
        sw = {}
        if a.events or not a.features:
            sw.update(study.EVENT_SWITCHES)
        if a.features:
            sw = {} if not a.events else sw
            sw.update(study.FEATURE_SWITCHES)
        table = study.ablate(sw, a.scenario, a.reps, a.seed, a.workers)
        study.write_json(table, out / "ablation.json")
        study.ablation_csv(table, out / "ablation.csv")
    elif a.command == "sweep":
        write = study.write_json
        write(
            capacity_sweep(scenario_config(a.scenario), reps=a.reps, seed=a.seed),
            out / "sweep.json",
        )
    elif a.command == "sensitivity":
        study.write_json(
            study.sensitivity(a.scenario, a.pct, a.reps, a.seed, a.workers),
            out / "sensitivity.json",
        )
    elif a.command == "policies":
        study.write_json(
            study.policies("S7_demo", a.reps, a.seed, a.workers), out / "policies.json"
        )
    elif a.command == "figures":
        make_figures(out, a.reps, a.seed)
    elif a.command == "final":
        for fname, sw in (
            ("ablation_events", study.EVENT_SWITCHES),
            ("ablation_features", study.FEATURE_SWITCHES),
        ):
            t = study.ablate(sw, a.scenario, a.reps, a.seed, a.workers)
            study.write_json(t, out / f"{fname}.json")
            study.ablation_csv(t, out / f"{fname}.csv")
        study.write_json(
            study.sensitivity(a.scenario, a.pct, max(10, a.reps // 2), a.seed, a.workers),
            out / "sensitivity.json",
        )
        study.write_json(
            study.policies("S7_demo", a.reps, a.seed, a.workers), out / "policies.json"
        )
        rep = study.run_arm(
            study.make_config(a.scenario), study.seeds_for(a.reps, a.seed), a.workers
        )
        study.write_json(
            {"metrics": study.summarize(rep), "rows": rep}, out / "replicate_S7_full.json"
        )
        make_figures(out, a.reps, a.seed)
        from .register import markdown

        Path("docs").mkdir(exist_ok=True)
        Path("docs/distributions.md").write_text(markdown())
    return 0


def make_figures(out, reps: int, seed: int):
    """F1-F5, F7-F10, F12 from results already in ``out`` plus a few fresh runs."""
    from . import figures, study

    fig_dir = out / "figures"
    seeds = study.seeds_for(min(reps, 10), seed)
    models = []
    for s in seeds:
        m = ElectionModel(scenario_config("S7_full"), seed=s)
        m.run_to_end()
        models.append(m)
    figures.queue_series(models, fig_dir)
    figures.distributions(models[0], fig_dir)
    by_scenario = {}
    for sc in ("S1_flat_day", "S3_opening_rush", "S7_full"):
        by_scenario[sc] = study.run_arm(study.make_config(sc), seeds)
    figures.utilization(by_scenario, fig_dir)
    rep = out / "replicate_S7_full.json"
    rows = figures.load(rep)["rows"] if rep.exists() else by_scenario["S7_full"]
    figures.convergence(rows, 0.5, fig_dir)
    for fname, name, title in (
        ("ablation_events.json", "F7_event_ablation", "Random events: off minus full"),
        ("ablation_features.json", "F9_feature_ablation", "Agent features: off minus full"),
    ):
        if (out / fname).exists():
            figures.ablation(figures.load(out / fname), fig_dir, name, title)
    if (out / "policies.json").exists():
        figures.policies(figures.load(out / "policies.json"), fig_dir)
    if (out / "sensitivity.json").exists():
        figures.tornado(figures.load(out / "sensitivity.json"), fig_dir)


def legacy_main(argv):
    p = argparse.ArgumentParser(description="Replicated runs of a scenario")
    p.add_argument("scenario", nargs="?", default="S3_opening_rush", choices=sorted(SCENARIOS))
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sweep", action="store_true", help="S5: capacity sweep of the scenario")
    a = p.parse_args(argv)
    cfg = scenario_config(a.scenario)
    if a.sweep:
        out = capacity_sweep(cfg, reps=a.reps, seed=a.seed)
    else:
        out = run_replications(cfg, a.reps, a.seed)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())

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


def scenario_config(name: str | None = None, overrides: dict | None = None) -> Config:
    """Scenario dict (or defaults) with ``overrides`` applied on top, key by key."""
    if name is not None and name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    merged = {**(SCENARIOS[name] if name else {}), **(overrides or {})}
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


def main(argv=None):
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

"""Experiments of specs/05: paired ablations, sensitivity, policy comparison, figures, register.

Seeded and reproducible. Replications run in a process pool; every arm of a comparison uses the
same seeds (common random numbers, valid because each component has its own RNG stream).

uv run python -m electoral.experiments ablate --reps 30 --out results/final
"""

import copy
import csv
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .analysis import paired_difference, significant
from .config import Config
from .metrics import metrics
from .model import ElectionModel

BASE = "S7_full"
OUTCOMES = (
    "time_in_station_all_mean_s",
    "overrun_s",
    "rate_abandoned",
    "wait_verification_p90_s",
    "voted_count",
    "prep_delay_s",
)

EVENT_SWITCHES = {
    "absence": {
        "random_events": {"absence": {"enabled": False}},
        "officials": {"force_absent": []},
    },
    "list_stall": {"random_events": {"list_stall": {"rate_per_h": 0.0}}},
    "booth_incident": {"random_events": {"booth": {"rate_per_h": 0.0}}},
    "surge": {"random_events": {"surge": {"rate_per_h": 0.0}}},
    "earthquake": {"p_earthquake_per_minute": 0.0},
    "count_discrepancy": {"post_vote": {"p_discrepancy": 0.0}},
    "prep_failure": {"prep": {"p_prep_fail": 0.0}},
}
FEATURE_SWITCHES = {
    "reneging": {"agents": {"renege": False}},
    "courtesy": {"agents": {"courtesy": {"enabled": False}}},
    "jockeying": {"agents": {"jockey": {"enabled": False}}},
    "adaptive_staffing": {"staffing": {"adaptive": False}},
    "notice_board": {"agents": {"notice_board": {"enabled": False}}},
    "retry": {"agents": {"retry": {"enabled": False}}},
}


def seeds_for(reps: int, seed: int) -> list[int]:
    return [int(s) for s in np.random.SeedSequence(seed).generate_state(reps)]


def _deep(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def make_config(scenario: str, overrides: dict | None = None) -> dict:
    from .experiments import SCENARIOS

    return _deep(Config.from_dict(SCENARIOS[scenario]).to_dict(), overrides or {})


def run_one(args) -> dict:
    """One replication -> a flat dict of the outcomes (picklable for the process pool)."""
    cfg_dict, seed = args
    m = ElectionModel(Config.from_dict(cfg_dict), seed=seed)
    m.advance(10 * 86_400)  # safety cap: a run that cannot finish must fail, not hang the pool
    if not m.finished:
        raise RuntimeError(f"run did not finish (seed {seed}, clock {m.clock})")
    return outcomes(m)


def outcomes(m) -> dict:
    mt = metrics(m)
    log = m.log
    vs = m.voters
    prio = [v.t["verif_start"] - v.t["arrival"] for v in vs if v.priority and "verif_start" in v.t]
    other = [
        v.t["verif_start"] - v.t["arrival"] for v in vs if not v.priority and "verif_start" in v.t
    ]
    arrived = max(1, mt["counts"]["arrived"])
    reasons = {}
    for e in log:
        if e["type"] == "abandon":
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    evac = sum(len(e["affected_voters"]) for e in log if e["type"] == "earthquake")
    # an evacuee "returns" if they came back and stayed (a return followed by an abandon is a leave)
    returned = sum(1 for e in log if e["type"] == "return") - sum(
        1 for e in log if e["type"] == "abandon" and e["reason"] == "return"
    )
    w = mt["wait_s"]["verification"]
    ws = m.waits["verification"]
    out = {
        "time_in_station_all_mean_s": mt["time_in_station_s"]["all"]["mean"],
        "time_in_station_voted_mean_s": mt["time_in_station_s"]["voted"]["mean"],
        "overrun_s": mt["overrun_s"],
        "rate_abandoned": mt["outcome_rates"]["abandoned"],
        "rate_voted": mt["outcome_rates"]["voted"],
        "voted_count": mt["counts"]["voted"],
        "wait_verification_mean_s": w["mean"],
        "wait_verification_p90_s": float(np.percentile(ws, 90)) if ws else None,
        "wait_priority_mean_s": float(np.mean(prio)) if prio else None,
        "wait_other_mean_s": float(np.mean(other)) if other else None,
        "fairness_ratio": (float(np.mean(prio) / np.mean(other)) if prio and other else None),
        "queue_booth_mean": mt["queues"]["booth"]["mean"],
        "utilization_booth": mt["utilization"]["booth"],
        "utilization_verification": mt["utilization"]["verification"],
        "utilization_urn": mt["utilization"]["urn"],
        "evacuated": evac,
        "return_rate": (returned / evac) if evac else None,
        "abandoned_earthquake": mt["counts"]["abandoned_earthquake"] / arrived,
        "p_hat": mt["result"]["p_hat"],
        **(
            {
                "prep_delay_s": mt["post_vote"]["prep_delay_s"],
                "count_s": mt["post_vote"]["count_s"],
                "recounts": mt["post_vote"]["recounts"],
                "prep_failures": mt["post_vote"]["prep_failures"],
            }
            if "post_vote" in mt
            else {}
        ),
        **{f"abandon_{k}": v / arrived for k, v in reasons.items()},
        **{f"agents_{k}": v for k, v in mt["agents"].items() if isinstance(v, int)},
        **{f"events_{k}": v for k, v in mt["events"].items()},
    }
    return {k: v for k, v in out.items() if v is not None}


def run_arm(cfg_dict: dict, seeds: list[int], workers: int | None = None) -> list[dict]:
    jobs = [(cfg_dict, s) for s in seeds]
    workers = workers or min(8, os.cpu_count() or 1)
    if workers <= 1 or len(jobs) < 2:
        return [run_one(j) for j in jobs]
    # spawn, not fork: a forked pool hung after the first arm
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(run_one, jobs, chunksize=max(1, len(jobs) // (workers * 2))))


def column(rows, key):
    return np.array([r.get(key, 0.0) for r in rows], dtype=float)


def summarize(rows: list[dict]) -> dict:
    out = {}
    keys = sorted({k for r in rows for k in r})
    for k in keys:
        x = np.array([r[k] for r in rows if k in r], dtype=float)
        half = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
        out[k] = {
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
            "ci95": [float(x.mean() - half), float(x.mean() + half)],
            "n": len(x),
        }
    return out


def ablate(switches: dict, scenario=BASE, reps=30, seed=1, workers=None) -> dict:
    """Full model vs the model with one switch off, same seeds. Differences are off - full."""
    seeds = seeds_for(reps, seed)
    full_cfg = make_config(scenario)
    full = run_arm(full_cfg, seeds, workers)
    table = {
        "scenario": scenario,
        "reps": reps,
        "seed": seed,
        "outcomes": list(OUTCOMES),
        "full_mean": {o: float(column(full, o).mean()) for o in OUTCOMES},
        "switches": {},
    }
    for name, over in switches.items():
        off = run_arm(make_config(scenario, over), seeds, workers)
        row = {}
        for o in OUTCOMES:
            d = paired_difference(column(off, o), column(full, o))
            d["significant"] = significant(d, table["full_mean"][o])
            row[o] = d
        table["switches"][name] = {
            "outcomes": row,
            "significant_any": any(r["significant"] for r in row.values()),
        }
    return table


SENSITIVITY_PARAMS = {
    "p_doc_valid": ("p_doc_valid",),
    "booth_service_max_min": ("resources", "booths", "service", "max"),
    "verification_service_max_min": ("resources", "verifiers", "service", "max"),
    "balk_tolerance_frac": ("agents", "balk", "tolerance_frac"),
    "balk_kappa_per_min": ("agents", "balk", "kappa_per_min"),
    "stage_patience_gain": ("agents", "stage_patience_gain"),
    "fatigue_phi": ("officials", "fatigue", "phi"),
    "official_skill_cv": ("officials", "cv_skill"),
    "p_late": ("officials", "p_late"),
    "list_stall_rate_per_h": ("random_events", "list_stall", "rate_per_h"),
    "booth_incident_rate_per_h": ("random_events", "booth", "rate_per_h"),
    "surge_rate_per_h": ("random_events", "surge", "rate_per_h"),
    "courtesy_y_max": ("agents", "courtesy", "y_max"),
}


def _scaled(cfg: dict, path: tuple, factor: float) -> dict:
    out = copy.deepcopy(cfg)
    node = out
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = node[path[-1]] * factor
    if path[-1] in ("max",):
        node[path[-1]] = max(node.get("min", 0) + 1, round(node[path[-1]]))
    if isinstance(node[path[-1]], float) and path[-1].startswith("p_"):
        node[path[-1]] = min(1.0, node[path[-1]])
    return out


def sensitivity(scenario=BASE, pct=25, reps=20, seed=1, workers=None, params=None) -> dict:
    seeds = seeds_for(reps, seed)
    base_cfg = make_config(scenario)
    base = run_arm(base_cfg, seeds, workers)
    res = {
        "scenario": scenario,
        "pct": pct,
        "reps": reps,
        "seed": seed,
        "outcomes": list(OUTCOMES),
        "base_mean": {o: float(column(base, o).mean()) for o in OUTCOMES},
        "params": {},
    }
    for name in params or SENSITIVITY_PARAMS:
        path = SENSITIVITY_PARAMS[name]
        entry = {}
        for sign, label in ((-1, "low"), (1, "high")):
            cfg = _scaled(base_cfg, path, 1 + sign * pct / 100)
            rows = run_arm(cfg, seeds, workers)
            entry[label] = {
                o: paired_difference(column(rows, o), column(base, o)) for o in OUTCOMES
            }
        res["params"][name] = entry
    return res


POLICIES = {
    "coin+restart": {"earthquake_response": {"return_model": "coin", "resume_policy": "restart"}},
    "coin+continue": {
        "earthquake_response": {"return_model": "coin", "resume_policy": "continue_stage"}
    },
    "utility+restart": {
        "earthquake_response": {"return_model": "utility", "resume_policy": "restart"}
    },
    "utility+continue": {
        "earthquake_response": {"return_model": "utility", "resume_policy": "continue_stage"}
    },
}
POLICY_OUTCOMES = (
    "return_rate",
    "abandoned_earthquake",
    "voted_count",
    "overrun_s",
    "time_in_station_all_mean_s",
)


def policies(scenario="S7_demo", reps=30, seed=1, workers=None) -> dict:
    """Earthquake at minute 120 under each (return model, resume policy). Paired seeds."""
    seeds = seeds_for(reps, seed)
    out = {"scenario": scenario, "reps": reps, "seed": seed, "policies": {}}
    arms = {}
    for name, over in POLICIES.items():
        cfg = make_config(scenario, {**over, "earthquake_at_min": 120})
        rows = run_arm(cfg, seeds, workers)
        arms[name] = rows
        out["policies"][name] = {o: summarize(rows).get(o) for o in POLICY_OUTCOMES}
    ref = arms["coin+restart"]
    out["vs_coin_restart"] = {
        name: {o: paired_difference(column(rows, o), column(ref, o)) for o in POLICY_OUTCOMES}
        for name, rows in arms.items()
        if name != "coin+restart"
    }
    return out


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def ablation_csv(table: dict, path: Path):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["switch", "outcome", "mean_diff", "ci_low", "ci_high", "significant"])
        for name, sw in table["switches"].items():
            for o, d in sw["outcomes"].items():
                lo, hi = d["ci95"]
                w.writerow([name, o, d["mean"], lo, hi, d["significant"]])

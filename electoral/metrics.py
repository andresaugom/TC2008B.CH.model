"""Run metrics and the election estimator (SIMULATION_SPEC.md, section 6).

All times are in seconds (ticks). ``metrics(model)`` is valid at any time; the election result is
revealed only once the station has finished (``reveal_tally: at_close``) unless configured
``always``. Individual votes are never exposed, only aggregate tallies.
"""

import math

import numpy as np
from scipy import stats

from . import agents as A

Z95 = 1.96
STAGES = ("verification", "booth", "urn")


def _summary(values) -> dict:
    if len(values) == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    a = np.asarray(values, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
    }


def stage_waits(model) -> dict[str, list[int]]:
    """Time spent in each queue, one entry per visit (evacuations cut a visit short)."""
    return model.waits


def election_result(model, force: bool = False) -> dict:
    """Sample proportion p_hat = n_A / n with SE, 95% CI (normal approximation) and z test."""
    cfg = model.config
    if not (force or model.finished or model.tally_revealed or cfg.reveal_tally == "always"):
        return {"revealed": False}
    tally = model.tally()
    if cfg.multi_party:
        return _multiparty_result(model, tally)
    a, b = tally["A"], tally["B"]
    n = a + b
    out = {
        "revealed": True,
        "parties": list(cfg.parties),
        "votes": {cfg.parties[0]: a, cfg.parties[1]: b},
        "n": n,
        "p_true": cfg.p_vote_A,
    }
    if n == 0:
        return {
            **out,
            "p_hat": None,
            "se": None,
            "ci95": None,
            "z": None,
            "p_value": None,
            "winner": None,
            "tie": True,
        }
    p_hat = a / n
    se = math.sqrt(p_hat * (1 - p_hat) / n)
    z = (p_hat - 0.5) / math.sqrt(0.25 / n)
    return {
        **out,
        "p_hat": p_hat,
        "se": se,
        "ci95": [p_hat - Z95 * se, p_hat + Z95 * se],
        "z": z,  # H0: p = 0.5
        "p_value": float(2 * stats.norm.sf(abs(z))),
        # Tie rule: equal counts give no winner
        "winner": None if a == b else cfg.parties[0] if a > b else cfg.parties[1],
        "tie": a == b,
    }


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    """Wilson score interval for a proportion."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def _multiparty_result(model, tally: dict) -> dict:
    """Per-party p_hat with Wilson intervals; winner by a z test on the top two (specs/03 4)."""
    cfg = model.config
    votes = {p: tally[p] for p in cfg.parties}
    null = tally["null"]
    valid = sum(votes.values())
    out = {
        "revealed": True,
        "multi_party": True,
        "parties": list(cfg.parties),
        "votes": {**votes, "null": null},
        "n": valid,
        "n_total": valid + null,
        "p_true": cfg.shares(),
        "p_null_true": cfg.p_null,
    }
    if valid == 0:
        return {**out, "p_hat": None, "ci95": None, "null_rate": None, "winner": None, "tie": True}
    p_hat = {p: v / valid for p, v in votes.items()}
    ranked = sorted(votes, key=lambda p: (-votes[p], p))
    first, second = ranked[0], ranked[1]
    p1, p2 = p_hat[first], p_hat[second]
    var = (p1 + p2 - (p1 - p2) ** 2) / valid
    z = (p1 - p2) / math.sqrt(var) if var > 0 else None
    tie = votes[first] == votes[second]
    return {
        **out,
        "p_hat": p_hat,
        "ci95": {p: wilson(v, valid) for p, v in votes.items()},
        "null_rate": null / (valid + null),
        "null_ci95": wilson(null, valid + null),
        "z_top_two": z,
        "p_value_top_two": float(2 * stats.norm.sf(abs(z))) if z is not None else None,
        "winner": None if tie else first,
        "tie": tie,
    }


def event_summary(model) -> dict:
    """Counts and durations of the discrete random events and the earthquake (specs/02)."""
    log = model.log
    inc = [e for e in log if e["type"] == "incident"]
    by = lambda k: [e for e in inc if e["kind"] == k]  # noqa: E731
    quake = [e for e in log if e["type"] == "earthquake"]
    return {
        "absences": sum(1 for o in model.agency.officials if o.state == "AUSENTE"),
        "list_stalls": len(by("list_stall")),
        "list_stall_s": sum(e["duration_s"] for e in by("list_stall")),
        "booth_incidents": len(by("booth")),
        "booth_down_s": sum(e["duration_s"] for e in by("booth")),
        "surges": sum(1 for e in log if e["type"] == "surge"),
        "surge_voters": len(model.surge_voter_ids),
        "earthquakes": len(quake),
        "evacuated": sum(len(e["affected_voters"]) for e in quake),
        "returned": sum(1 for e in log if e["type"] == "return")
        - sum(1 for e in log if e["type"] == "abandon" and e["reason"] == "return"),
        "injections": len(model.injections),
    }


def metrics(model) -> dict:
    cfg = model.config
    voters = model.voters
    arrived = [v for v in voters if v.state != A.EN_CAMINO]
    done = [v for v in arrived if v.state in A.TERMINAL]
    voted = [v for v in done if v.state == A.FINALIZADO]
    samples = max(model.samples, 1)
    waits = stage_waits(model)

    counts = model.counters()
    counts["inside"] = len(model.inside())
    rates = {
        "voted": len(voted) / len(arrived) if arrived else None,
        "abandoned": counts["abandoned"] / len(arrived) if arrived else None,
        "invalid_document": counts["invalid"] / len(arrived) if arrived else None,
        "abandoned_earthquake": counts["abandoned_earthquake"] / len(arrived) if arrived else None,
    }

    exits = [v.t["exit"] for v in done]
    by_hour: dict[int, int] = {}
    for v in voted:
        by_hour[v.t["exit"] // 3600] = by_hour.get(v.t["exit"] // 3600, 0) + 1
    hours = (model.voting_end if model.voting_end is not None else model.clock) / 3600

    servers = {"verification": model.verifiers, "booth": model.booths, "urn": model.urns}
    utilization = {
        name: sum(s.busy_ticks for s in group) / max(1, sum(s.open_ticks for s in group))
        for name, group in servers.items()
    }
    queues = {s: {"max": model.queue_max[s], "mean": model.queue_area[s] / samples} for s in STAGES}

    # Little's law for the queue of each stage: L = lambda_eff * W, with L the time-averaged queue
    # length, lambda_eff the entry rate and W the mean wait of those who entered and left.
    little = {}
    for s in STAGES:
        n_left = len(waits[s])
        L = model.queue_area[s] / samples
        lam = n_left / samples
        W = float(np.mean(waits[s])) if n_left else 0.0
        little[s] = {
            "L": L,
            "lambda_per_s": lam,
            "W_s": W,
            "lambda_W": lam * W,
            "abs_error": abs(L - lam * W),
        }

    return {
        "clock_s": model.clock,
        "finished": model.finished,
        "agents": model.agency.summary(),
        "events": event_summary(model),
        **({"post_vote": model.post.metrics()} if model.post else {}),
        "counts": counts,
        "outcome_rates": rates,
        "time_in_station_s": {
            "voted": _summary([v.time_in_station for v in voted]),
            "all": _summary([v.time_in_station for v in done]),
        },
        "wait_s": {
            s: {"mean": _summary(w)["mean"], "max": max(w) if w else None, "n": len(w)}
            for s, w in waits.items()
        },
        "queues": queues,
        "utilization": utilization,
        "throughput": {
            "voted_per_hour": len(voted) / hours if hours else None,
            "voted_by_hour_of_day": [
                by_hour.get(h, 0) for h in range(max(by_hour, default=-1) + 1)
            ],
        },
        "overrun_s": max(0, max(exits) - cfg.open_s) if exits and model.closed else 0,
        "collisions": {"groups": model.collision_groups, "tied_voters": model.tied_voters},
        "little": little,
        "result": election_result(model),
    }

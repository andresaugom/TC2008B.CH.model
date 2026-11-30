"""Validation card (specs/03 section 7): the calibrated model against the real casilla.

Honest by construction: the card says which rows are consistency checks (the shares come from the
same data) and that queue waits and abandonment are NOT validated (no real data for them).
"""

import json
import math

import numpy as np

from .config import Config
from .metrics import metrics
from .model import ElectionModel
from .profiles import DATA_DIR, load_profile

NOT_VALIDATED = ["queue waits", "abandonment", "service times", "arrival profile"]


def _ci(x) -> tuple[float, list[float]]:
    x = np.asarray(x, dtype=float)
    mean = float(x.mean())
    half = 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return mean, [mean - half, mean + half]


def _row(name, real, sims, note="", by_construction=False):
    if real is None or not sims:
        return {
            "quantity": name,
            "real": real,
            "simulated": None,
            "ci95": None,
            "within_ci": None,
            "by_construction": by_construction,
            "note": note,
        }
    mean, ci = _ci(sims)
    return {
        "quantity": name,
        "real": real,
        "simulated": mean,
        "ci95": ci,
        "within_ci": bool(ci[0] <= real <= ci[1]),
        "by_construction": by_construction,
        "note": note,
    }


def run_once(config: Config, seed: int) -> dict:
    m = ElectionModel(config, seed=seed)
    m.run_to_end()
    mt = metrics(m)
    res = mt["result"]
    out = {
        "votes_cast": mt["counts"]["voted"],
        "null_rate": res.get("null_rate"),
        "p_hat": res.get("p_hat"),
        "prep_delay_s": (mt.get("post_vote") or {}).get("prep_delay_s"),
    }
    return out


def validation_card(
    profile_id: str, config: Config, reps: int = 10, seed: int = 0, profile_dir=None, fit_path=None
) -> dict:
    prof = load_profile(profile_id, profile_dir)
    t = prof["validation_targets"]
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(reps)]
    runs = [run_once(config, s) for s in seeds]
    n_real = prof["config"]["n_voters"]
    lista = t.get("lista_nominal")
    rows = [
        _row(
            "votes cast",
            n_real,
            [r["votes_cast"] for r in runs],
            "n_voters is set to the real count (parameterization); abandonment makes the "
            "simulated count lower, which is the model's own behavior, not a calibration",
            by_construction=True,
        ),
        _row(
            "null-vote rate",
            t.get("null_rate"),
            [r["null_rate"] for r in runs if r["null_rate"] is not None],
            "consistency check: p_null comes from the same data",
        ),
    ]
    for party, share in t["vote_shares"].items():
        sims = [r["p_hat"][party] for r in runs if r["p_hat"]]
        rows.append(
            _row(
                f"vote share {party}",
                share,
                sims,
                "consistency check: the shares come from the same data",
            )
        )
    rows.append(
        _row(
            "turnout",
            t.get("turnout"),
            [r["votes_cast"] / lista for r in runs] if lista else [],
            "votes cast over the lista nominal",
        )
    )
    fit = fit_path or DATA_DIR / "prep_delay_fit.json"
    try:
        fitted = json.loads(open(fit).read())
    except (OSError, json.JSONDecodeError):
        fitted = None
    delays = [r["prep_delay_s"] for r in runs if r["prep_delay_s"] is not None]
    rows.append(
        _row(
            "PREP delay median (s)",
            fitted["median_min"] * 60 if fitted else None,
            delays,
            "fitted from the district's casillas; real = capture minus reception, "
            "simulated = closing to publication"
            if fitted
            else "no fit available: the specs/04 placeholders are used",
        )
    )
    return {
        "profile": profile_id,
        "reps": reps,
        "seed": seed,
        "rows": rows,
        "not_validated": NOT_VALIDATED,
        "assumed": prof.get("assumed", []),
        "source": prof["source"],
    }

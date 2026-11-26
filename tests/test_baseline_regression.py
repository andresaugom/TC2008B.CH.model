"""S0_baseline must reproduce the teacher's script statistically (SIMULATION_SPEC.md, 7.4).

The random streams differ, so runs are not equal: the means over R replications must agree
within the sampling error of the difference (3 standard errors, to keep the test stable).
"""

import builtins
import contextlib
import io
import math
import random
from pathlib import Path

import numpy as np
import pytest

from electoral import ElectionModel, metrics, scenario_config

BASELINE = Path(__file__).resolve().parent.parent / "baseline.py"
REPS = 20
OPEN_MIN = 600


class FixedRandom(random.Random):
    def seed(self, *args, **kwargs):  # the baseline calls random.seed() at import: ignore it
        if not getattr(self, "_locked", False):
            super().seed(*args, **kwargs)
            self._locked = True


def run_baseline(seed: int) -> dict:
    src = BASELINE.read_text().replace(
        "PROB_SISMO_POR_MINUTO = 0.0002", "PROB_SISMO_POR_MINUTO = 0"
    )
    rng = FixedRandom(seed)
    rng.seed(seed)
    ns = {"__name__": "baseline"}
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        return rng if name == "random" else real_import(name, *a, **k)

    builtins.__import__ = fake_import
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, str(BASELINE), "exec"), ns)
    finally:
        builtins.__import__ = real_import
    vs = ns["votantes"]
    return {
        "avg_all_min": sum(v.salida - v.llegada for v in vs) / len(vs),
        "abandoned": sum(v.estado == "Abandonó" for v in vs) / len(vs),
        "invalid": sum(v.estado == "Documento inválido" for v in vs) / len(vs),
        "overrun_min": max(0, max(v.salida for v in vs) - OPEN_MIN),
    }


def run_model(seed: int) -> dict:
    m = ElectionModel(scenario_config("S0_baseline"), seed=seed)
    m.run_to_end()
    r = metrics(m)
    return {
        "avg_all_min": r["time_in_station_s"]["all"]["mean"] / 60,
        "abandoned": r["outcome_rates"]["abandoned"],
        "invalid": r["outcome_rates"]["invalid_document"],
        "overrun_min": r["overrun_s"] / 60,
    }


@pytest.fixture(scope="module")
def runs():
    return {
        "base": [run_baseline(s) for s in range(1, REPS + 1)],
        "model": [run_model(s) for s in range(1001, 1001 + REPS)],
    }


@pytest.mark.parametrize("key", ["avg_all_min", "abandoned", "invalid", "overrun_min"])
def test_s0_matches_the_baseline(key, runs):
    a = np.array([r[key] for r in runs["base"]])
    b = np.array([r[key] for r in runs["model"]])
    se = math.sqrt(a.var(ddof=1) / REPS + b.var(ddof=1) / REPS)
    assert abs(a.mean() - b.mean()) <= 3 * se, (key, a.mean(), b.mean(), se)

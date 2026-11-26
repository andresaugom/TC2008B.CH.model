"""Simulation configuration (see SIMULATION_SPEC.md, sections 3, 5 and 9).

``Config`` is a frozen dataclass built from plain dicts (JSON from the API, or Python). Defaults
are the spec's default configuration. The teacher's baseline is the scenario ``S0_baseline`` in
``experiments.py``. Unknown keys and out-of-range values raise ``ValueError``.
"""

import copy
from dataclasses import dataclass, field, fields, replace

from .distributions import make_distribution

TICKS_PER_MIN = 60  # 1 tick = 1 simulated second

ARRIVAL_MODES = ("instants", "interarrival")
ARRIVAL_PROFILES = ("uniform", "normal", "gamma", "beta")
VERIFIER_CHOICES = ("first_free", "random_free")
TIEBREAKS = ("random", "id")
ABANDON_RULES = ("queue_fraction", "queue_absolute")
DOC_CHECK_STAGES = ("booth", "verification")
REVEAL = ("at_close", "always")
UNITS = {"min": 60, "s": 1}


def _default_resources():
    return {
        "verifiers": {
            "count": 3,
            "choice": "first_free",
            "service": {"dist": "uniform_int", "min": 2, "max": 7, "unit": "min"},
        },
        "booths": {
            "count": 2,
            "service": {"dist": "uniform_int", "min": 3, "max": 9, "unit": "min"},
        },
        # "ballot_deposit": a few seconds. The baseline's 4-10 min is scenario S0.
        "urn": {
            "count": 1,
            "service": {"dist": "uniform", "min": 0.25, "max": 1.0, "unit": "min"},
        },
    }


def default_arrival_params(mode: str, dist: str, open_min: float) -> dict:
    """Illustrative parameters of the spec (table in 5.1); all are placeholders to calibrate."""
    if mode == "interarrival":
        return {
            "uniform_int": {"min": 1, "max": 4},
            "uniform": {"min": 0.0, "max": 1.0},
            "gamma": {"alpha": 2.0, "scale_min": 1.25},
            "normal": {"mean": 2.5, "sd": 1.0},
            "exponential": {"scale_min": 2.5},
        }.get(dist, {})
    return {
        "uniform": {"min": 0.0, "max": open_min},
        "normal": {"mean": open_min / 2, "sd": open_min / 6},
        "gamma": {"alpha": 2.0, "scale_min": 120.0},
        "beta": {"alpha": 2.0, "beta": 3.0},
    }.get(dist, {})


@dataclass(frozen=True)
class Config:
    # --- time
    open_duration_min: float = 600.0  # arrivals in [0, T]; assumed 08:00-18:00 (placeholder)
    arrival_resolution_s: int = 60  # arrival instants are quantized to this many seconds
    # --- voters
    n_voters: int = 200
    p_senior: float = 0.15  # placeholder
    p_mobility_limited: float = 0.05  # placeholder
    p_pregnant: float = 0.02  # placeholder
    p_infant: float = 0.03  # placeholder: voter arrives carrying a small child
    p_official: float = 0.02  # placeholder: polling-station staff voting at their own station
    p_doc_valid: float = 0.90  # baseline
    p_vote_A: float = 0.50  # ground truth the estimator tries to recover
    parties: tuple[str, str] = ("Rojo", "Azul")  # party A ("Rojo") = vote 1, B ("Azul") = 0
    priority_tiebreak: str = "random"
    doc_check_stage: str = "booth"  # baseline checks it when called to a booth
    # --- processes (dict-valued; see the spec's section 9 for the shape)
    arrivals: dict = field(
        default_factory=lambda: {"mode": "instants", "dist": "gamma", "params": None}
    )
    resources: dict = field(default_factory=_default_resources)
    abandonment: dict = field(
        default_factory=lambda: {
            "rule": "queue_fraction",
            "thresholds": [0.20, 0.40],
            "probabilities": [0.10, 0.40, 0.80],
        }
    )
    reveal_tally: str = "at_close"
    # --- earthquake (external event, at most one per run; 0 disables it)
    p_earthquake_per_minute: float = 0.0
    closure_minutes: int = 20  # station stays closed this long
    p_return: float = 0.60  # each evacuee comes back with this probability

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_dict(cls, data: dict | None = None) -> "Config":
        """Build from user input. Nested dicts override the matching defaults key by key."""
        data = copy.deepcopy(data or {})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        base = cls()
        changes = {}
        for k, v in data.items():
            if k in ("arrivals", "resources", "abandonment"):
                if not isinstance(v, dict):
                    raise ValueError(f"{k} must be an object")
            if k == "parties":
                v = tuple(v)
            elif k == "arrivals":
                v = _merge_arrivals(base.arrivals, v, data.get("open_duration_min", 600.0))
            elif k == "resources":
                v = _merge_resources(base.resources, v)
            elif k == "abandonment":
                v = {**base.abandonment, **v}
                for key in ("thresholds", "probabilities"):
                    if isinstance(v.get(key), tuple):
                        v[key] = list(v[key])
            changes[k] = v
        cfg = replace(base, **changes)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        out = {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)}
        out["parties"] = list(self.parties)
        return out

    # ------------------------------------------------------------------ derived values

    @property
    def open_s(self) -> int:
        return round(self.open_duration_min * TICKS_PER_MIN)

    @property
    def arrival_mode(self) -> str:
        return self.arrivals["mode"]

    def arrival_distribution(self):
        """Distribution (minutes) of the arrival instant or of the inter-arrival gap."""
        a = self.arrivals
        params = a.get("params")
        if params is None:
            params = default_arrival_params(a["mode"], a["dist"], self.open_duration_min)
        spec = {"dist": a["dist"], **params}
        if a["mode"] == "instants":
            if a["dist"] == "beta":
                spec.setdefault("scale", self.open_duration_min)
            return make_distribution(spec, lo=0.0, hi=self.open_duration_min)
        return make_distribution(spec, lo=0.0)

    def service_distribution(self, resource: str):
        """(distribution, seconds per unit) for a resource's service time."""
        spec = dict(self.resources[resource]["service"])
        unit = spec.pop("unit", "min")
        return make_distribution(spec, lo=0.0), UNITS[unit]

    # ------------------------------------------------------------------ validation

    def validate(self) -> None:
        def check(cond, msg):
            if not cond:
                raise ValueError(msg)

        def prob(name):
            p = getattr(self, name)
            check(isinstance(p, (int, float)) and 0 <= p <= 1, f"{name} must be in [0, 1]")

        check(isinstance(self.n_voters, int) and self.n_voters >= 1, "n_voters must be >= 1")
        check(self.open_duration_min > 0, "open_duration_min must be > 0")
        check(
            isinstance(self.arrival_resolution_s, int) and self.arrival_resolution_s >= 1,
            "arrival_resolution_s must be an integer >= 1",
        )
        for name in (
            "p_senior",
            "p_mobility_limited",
            "p_pregnant",
            "p_infant",
            "p_official",
            "p_doc_valid",
            "p_vote_A",
            "p_earthquake_per_minute",
            "p_return",
        ):
            prob(name)
        check(
            isinstance(self.closure_minutes, int) and self.closure_minutes >= 1,
            "closure_minutes must be an integer >= 1",
        )
        check(len(self.parties) == 2, "parties must have exactly two names (A, B)")
        check(self.priority_tiebreak in TIEBREAKS, f"priority_tiebreak must be in {TIEBREAKS}")
        check(self.doc_check_stage in DOC_CHECK_STAGES, f"doc_check_stage in {DOC_CHECK_STAGES}")
        check(self.reveal_tally in REVEAL, f"reveal_tally must be in {REVEAL}")

        a = self.arrivals
        check(set(a) <= {"mode", "dist", "params"}, "arrivals keys: mode, dist, params")
        check(a.get("mode") in ARRIVAL_MODES, f"arrivals.mode must be in {ARRIVAL_MODES}")
        if a["mode"] == "instants":
            check(a.get("dist") in ARRIVAL_PROFILES, f"arrivals.dist must be in {ARRIVAL_PROFILES}")
        check(isinstance(a.get("dist"), str), "arrivals.dist is required")
        self.arrival_distribution()

        check(
            set(self.resources) == {"verifiers", "booths", "urn"}, "resources: verifiers/booths/urn"
        )
        for name, r in self.resources.items():
            allowed = {"count", "service"} | ({"choice"} if name == "verifiers" else set())
            check(set(r) <= allowed, f"resources.{name} keys must be within {sorted(allowed)}")
            check(isinstance(r["count"], int) and r["count"] >= 1, f"{name}.count must be >= 1")
            check(r.get("service", {}).get("unit", "min") in UNITS, f"{name}.service.unit: min|s")
            self.service_distribution(name)
        check(
            self.resources["verifiers"].get("choice", "first_free") in VERIFIER_CHOICES,
            f"verifiers.choice must be in {VERIFIER_CHOICES}",
        )

        ab = self.abandonment
        check(set(ab) <= {"rule", "thresholds", "probabilities"}, "abandonment keys")
        check(ab.get("rule") in ABANDON_RULES, f"abandonment.rule must be in {ABANDON_RULES}")
        th, pr = ab.get("thresholds"), ab.get("probabilities")
        check(isinstance(th, (list, tuple)) and len(th) == 2, "abandonment.thresholds: 2 values")
        check(0 <= th[0] <= th[1], "abandonment.thresholds must be ascending and >= 0")
        check(isinstance(pr, (list, tuple)) and len(pr) == 3, "abandonment.probabilities: 3 values")
        check(all(0 <= p <= 1 for p in pr), "abandonment.probabilities must be in [0, 1]")


def _merge_arrivals(base: dict, override: dict, open_min: float) -> dict:
    out = {**base, **override}
    if "params" not in override:
        out["params"] = None  # filled with the profile's defaults on use
    if override.get("mode") == "interarrival" and "dist" not in override:
        out["dist"] = "uniform_int"
    return out


def _merge_resources(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for name, r in override.items():
        if name not in out:
            raise ValueError(f"unknown resource {name!r}; expected verifiers, booths, urn")
        if not isinstance(r, dict):
            raise ValueError(f"resources.{name} must be an object")
        out[name].update(r)
    return out

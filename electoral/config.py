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


def _default_features() -> dict:
    """Gap-closing feature sections (specs/01, 02, 04, 06). All off by default, so a default run
    is bit-identical to a run before they existed. Phase 0 only declares and validates them."""
    return {
        "officials": {
            "enabled": False,
            "cv_skill": 0.20,
            "p_absent": {
                "presidente": 0.05,
                "secretario": 0.08,
                "escrutador": 0.10,
                "suplente": 0.15,
            },
            "p_late": 0.15,
            "late_mean_min": 25.0,
            "setup": {"p_slow": 0.20, "remaining_mean_min": 12.0},
            "recruit_after_s": 600,
            "force_absent": [],  # roles that do not come (deterministic demos and tests)
            "fatigue": {
                "tau_up_s": 14400,
                "tau_down_s": 1800,
                "phi": 0.35,
                "f_break": 0.6,
                "break_mean_min": 8.0,
            },
        },
        "staffing": {
            "adaptive": False,
            "min_open_desks": 1,
            "max_open_desks": 6,
            "review_period_s": 300,
            "w_open_s": 600,
            "w_close_s": 180,
            "close_after_reviews": 2,
            "urn_requires_presidente": False,
        },
        "agents": {
            "decision_model": "queue_step",
            "queue_discipline": "shared",
            "renege": False,
            "stage_patience_gain": 0.5,
            "courtesy": {"enabled": False, "y_max": 0.5, "decline_p": 0.1},
            "jockey": {"enabled": False, "delta": 2, "min_wait_s": 60, "p_switch": 0.5},
            "retry": {
                "enabled": False,
                "p_retry": 0.25,
                "max_retries": 1,
                "cutoff_min_before_close": 20,
            },
            "balk": {"tolerance_frac": 0.5, "kappa_per_min": 0.4},
            "check_interval_s": 30,
            "notice_board": {"enabled": False, "max_age_s": 600},
        },
        "communication": {"enabled": False, "latency_ticks": 1},
        "random_events": {
            "absence": {"enabled": False},
            "list_stall": {"rate_per_h": 0.0, "median_min": 8.0, "sigma": 0.6},
            "booth": {"rate_per_h": 0.0, "mean_min": 12.0, "help_s": [120, 300]},
            "surge": {"rate_per_h": 0.0, "base": 4, "poisson_mean": 8.0, "spread_s": 60},
        },
        "earthquake_response": {
            "return_model": "coin",
            "resume_policy": "restart",
            "p_strong": 0.4,
            "closure_min": {"minor": 8, "strong": 25},
        },
        "post_vote": {"enabled": False, "p_discrepancy": 0.12, "p_transcribe": 0.02},
        "prep": {"delay_source": "placeholder", "p_prep_fail": 0.10},
    }


FEATURE_SECTIONS = tuple(_default_features())
AGENT_DECISION_MODELS = ("queue_step", "utility")
QUEUE_DISCIPLINES = ("shared", "per_desk")
RETURN_MODELS = ("coin", "utility")
RESUME_POLICIES = ("restart", "continue_stage")
PREP_DELAY_SOURCES = ("placeholder", "fitted")
SCHEMA_VERSION = 2
ROLE_NAMES = (
    "presidente",
    "secretario",
    "escrutador_1",
    "escrutador_2",
    "suplente_1",
    "suplente_2",
    "suplente_3",
)
SCHEDULABLE = ("surge", "list_stall", "booth_incident", "official_absence")


def _deep_merge(base: dict, override: dict, path: str) -> dict:
    """Key-by-key merge; an unknown key at any depth raises ValueError."""
    if not isinstance(override, dict):
        raise ValueError(f"{path} must be an object")
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k not in out:
            raise ValueError(f"unknown config key {path}.{k}")
        if isinstance(out[k], dict):
            out[k] = _deep_merge(out[k], v, f"{path}.{k}")
        else:
            out[k] = list(v) if isinstance(out[k], list) and isinstance(v, tuple) else v
    return out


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
    earthquake_at_min: float | None = None  # deterministic earthquake (demos, tests)
    # multi-party votes (specs/03 4); absent -> the two-party p_vote_A model of the baseline
    vote_shares: dict | None = None
    p_null: float = 0.0
    profile: str | None = None  # id of a calibration profile (provenance only; see profiles.py)
    # deterministic events: [{"at_min": 90, "event": "surge", "params": {...}}, ...]
    scheduled_events: list = field(default_factory=list)
    # --- gap-closing features (specs/): nested, validated, all off by default
    officials: dict = field(default_factory=lambda: _default_features()["officials"])
    staffing: dict = field(default_factory=lambda: _default_features()["staffing"])
    agents: dict = field(default_factory=lambda: _default_features()["agents"])
    communication: dict = field(default_factory=lambda: _default_features()["communication"])
    random_events: dict = field(default_factory=lambda: _default_features()["random_events"])
    earthquake_response: dict = field(
        default_factory=lambda: _default_features()["earthquake_response"]
    )
    post_vote: dict = field(default_factory=lambda: _default_features()["post_vote"])
    prep: dict = field(default_factory=lambda: _default_features()["prep"])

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
            if k in FEATURE_SECTIONS:
                v = _deep_merge(getattr(base, k), v, k)
            elif k == "parties":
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
    def multi_party(self) -> bool:
        """Several parties and/or null votes: the vote is categorical (specs/03 4)."""
        return self.vote_shares is not None or self.p_null > 0

    def shares(self) -> dict:
        """Share of each party among the valid votes."""
        if self.vote_shares is not None:
            return dict(self.vote_shares)
        return {self.parties[0]: self.p_vote_A, self.parties[1]: 1 - self.p_vote_A}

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
            "p_null",
        ):
            prob(name)
        check(
            isinstance(self.closure_minutes, int) and self.closure_minutes >= 1,
            "closure_minutes must be an integer >= 1",
        )
        check(
            self.earthquake_at_min is None
            or (isinstance(self.earthquake_at_min, (int, float)) and self.earthquake_at_min >= 0),
            "earthquake_at_min must be null or a number >= 0",
        )
        for ev in self.scheduled_events:
            check(
                isinstance(ev, dict)
                and set(ev) <= {"at_min", "event", "params"}
                and isinstance(ev.get("at_min"), (int, float))
                and 0 <= ev["at_min"] <= self.open_duration_min
                and ev.get("event") in SCHEDULABLE,
                f"scheduled_events entries need at_min in [0, T] and event in {SCHEDULABLE}",
            )
        if self.vote_shares is None:
            check(len(self.parties) == 2, "parties must have exactly two names (A, B)")
        else:
            vs = self.vote_shares
            check(isinstance(vs, dict) and len(self.parties) >= 2, "vote_shares needs >= 2 parties")
            check(set(vs) == set(self.parties), "vote_shares keys must be exactly the parties")
            check(
                all(isinstance(x, (int, float)) and x >= 0 for x in vs.values())
                and abs(sum(vs.values()) - 1.0) < 1e-6,
                "vote_shares must be non-negative and sum to 1 (over non-null votes)",
            )
        check(len(set(self.parties)) == len(self.parties), "party names must be distinct")
        check(self.profile is None or isinstance(self.profile, str), "profile must be a string")
        check(self.priority_tiebreak in TIEBREAKS, f"priority_tiebreak must be in {TIEBREAKS}")
        check(self.doc_check_stage in DOC_CHECK_STAGES, f"doc_check_stage in {DOC_CHECK_STAGES}")
        check(self.reveal_tally in REVEAL, f"reveal_tally must be in {REVEAL}")

        self._validate_features(check)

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

    def _validate_features(self, check) -> None:
        def num(path, d, key, lo=0.0, hi=None):
            v = d[key]
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v >= lo
            check(ok and (hi is None or v <= hi), f"{path}.{key} must be a number in [{lo}, {hi}]")

        def flag(path, d, key):
            check(isinstance(d[key], bool), f"{path}.{key} must be a boolean")

        o = self.officials
        flag("officials", o, "enabled")
        check(
            isinstance(o["force_absent"], list) and all(r in ROLE_NAMES for r in o["force_absent"]),
            f"officials.force_absent must be a list of roles in {ROLE_NAMES}",
        )
        num("officials", o, "cv_skill")
        for role, p in o["p_absent"].items():
            check(
                isinstance(p, (int, float)) and 0 <= p <= 1, f"officials.p_absent.{role} in [0,1]"
            )
        num("officials", o, "p_late", 0, 1)
        for key in ("late_mean_min", "recruit_after_s"):
            num("officials", o, key)
        for key in ("tau_up_s", "tau_down_s", "phi", "f_break", "break_mean_min"):
            num("officials.fatigue", o["fatigue"], key)
        check(o["fatigue"]["f_break"] <= 1, "officials.fatigue.f_break must be <= 1")
        check(o["fatigue"]["tau_up_s"] > 0 and o["fatigue"]["tau_down_s"] > 0, "fatigue tau > 0")

        st = self.staffing
        flag("staffing", st, "adaptive")
        flag("staffing", st, "urn_requires_presidente")
        for key in ("min_open_desks", "max_open_desks", "review_period_s", "close_after_reviews"):
            check(
                isinstance(st[key], int) and st[key] >= 1, f"staffing.{key} must be an integer >= 1"
            )
        check(st["max_open_desks"] <= 6, "staffing.max_open_desks must be <= 6")
        check(
            st["min_open_desks"] <= st["max_open_desks"], "staffing.min_open_desks > max_open_desks"
        )
        check(0 <= st["w_close_s"] <= st["w_open_s"], "staffing needs 0 <= w_close_s <= w_open_s")

        ag = self.agents
        check(
            ag["decision_model"] in AGENT_DECISION_MODELS,
            f"agents.decision_model in {AGENT_DECISION_MODELS}",
        )
        check(
            ag["queue_discipline"] in QUEUE_DISCIPLINES,
            f"agents.queue_discipline in {QUEUE_DISCIPLINES}",
        )
        flag("agents", ag, "renege")
        num("agents", ag, "stage_patience_gain")
        check(
            isinstance(ag["check_interval_s"], int) and ag["check_interval_s"] >= 1,
            "agents.check_interval_s >= 1",
        )
        for sub in ("courtesy", "jockey", "retry", "notice_board"):
            flag(f"agents.{sub}", ag[sub], "enabled")
        num("agents.courtesy", ag["courtesy"], "y_max", 0, 1)
        num("agents.courtesy", ag["courtesy"], "decline_p", 0, 1)
        num("agents.jockey", ag["jockey"], "p_switch", 0, 1)
        num("agents.retry", ag["retry"], "p_retry", 0, 1)
        num("agents.balk", ag["balk"], "tolerance_frac")
        num("agents.balk", ag["balk"], "kappa_per_min")
        check(
            not ag["jockey"]["enabled"] or ag["queue_discipline"] == "per_desk",
            "agents.jockey requires agents.queue_discipline = per_desk",
        )

        c = self.communication
        flag("communication", c, "enabled")
        check(
            isinstance(c["latency_ticks"], int) and c["latency_ticks"] >= 1,
            "communication.latency_ticks >= 1",
        )

        re_ = self.random_events
        flag("random_events.absence", re_["absence"], "enabled")
        for name in ("list_stall", "booth", "surge"):
            num(f"random_events.{name}", re_[name], "rate_per_h")
        num("random_events.list_stall", re_["list_stall"], "median_min")
        num("random_events.list_stall", re_["list_stall"], "sigma")
        num("random_events.booth", re_["booth"], "mean_min")
        hs = re_["booth"]["help_s"]
        check(
            isinstance(hs, list) and len(hs) == 2 and 0 <= hs[0] <= hs[1],
            "random_events.booth.help_s must be [a, b] with 0 <= a <= b",
        )
        for key in ("base", "poisson_mean", "spread_s"):
            num("random_events.surge", re_["surge"], key)

        er = self.earthquake_response
        check(
            er["return_model"] in RETURN_MODELS,
            f"earthquake_response.return_model in {RETURN_MODELS}",
        )
        check(
            er["resume_policy"] in RESUME_POLICIES,
            f"earthquake_response.resume_policy in {RESUME_POLICIES}",
        )
        num("earthquake_response", er, "p_strong", 0, 1)

        flag("post_vote", self.post_vote, "enabled")
        num("post_vote", self.post_vote, "p_discrepancy", 0, 1)
        num("post_vote", self.post_vote, "p_transcribe", 0, 1)
        check(
            self.prep["delay_source"] in PREP_DELAY_SOURCES,
            f"prep.delay_source in {PREP_DELAY_SOURCES}",
        )
        num("prep", self.prep, "p_prep_fail", 0, 1)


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

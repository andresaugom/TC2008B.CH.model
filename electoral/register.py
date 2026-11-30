"""Distribution register (specs/05 section 1): every stochastic component, with its justification.

``uv run python -m electoral.experiments register`` writes ``docs/distributions.md`` from here.
Status: P = placeholder (assumed, covered by sensitivity), D = data (to be replaced by real data).
"""

REGISTER = [
    # (component, distribution, justification, status, validation, config keys it covers)
    (
        "Voter arrivals (profile over the day)",
        "Gamma / Beta / Normal / Uniform on [0, T], sorted",
        "Independent arrivals of many voters are memoryless; the profile shapes the intensity over "
        "the day. Beta is bounded on [0, T] and flexible; Gamma gives an opening rush.",
        "P (shape), D (n)",
        "KS of gaps vs exponential; sensitivity to the profile family",
        ["arrivals", "arrival_resolution_s", "n_voters", "open_duration_min"],
    ),
    (
        "Priority attributes, document validity",
        "Bernoulli(p) per voter",
        "Binary independent traits.",
        "P; D if INEGI data arrives",
        "Empirical frequency vs p",
        ["p_senior", "p_mobility_limited", "p_pregnant", "p_infant", "p_official", "p_doc_valid"],
    ),
    (
        "Vote",
        "Bernoulli(p_A); Categorical(vote_shares) plus a null probability when calibrated",
        "Secret independent choice; the estimator of the class assumes i.i.d. votes.",
        "D",
        "Estimator coverage over replications",
        ["p_vote_A", "parties", "reveal_tally", "vote_shares", "p_null", "profile"],
    ),
    (
        "Verification service time",
        "Uniform integer {2..7} min",
        "Short clerical step with bounded duration (teacher's baseline).",
        "P",
        "Mean/variance match",
        ["resources.verifiers"],
    ),
    (
        "Booth time",
        "Uniform integer {3..9} min",
        "Reading, marking, folding: bounded and roughly symmetric (teacher's baseline).",
        "P",
        "Compared against Gamma/Lognormal in sensitivity",
        ["resources.booths"],
    ),
    (
        "Urn time",
        "Uniform(0.25, 1) min",
        "A very short task with little variance.",
        "P",
        "n/a",
        ["resources.urn"],
    ),
    (
        "Abandonment (baseline rule)",
        "Bernoulli with step probability by queue length",
        "Teacher's rule: abandonment grows with the queue.",
        "P",
        "Sensitivity",
        ["abandonment"],
    ),
    (
        "Official skill",
        "Gamma(1/cv^2, cv^2), mean 1",
        "Positive mean-one speed multiplier.",
        "P",
        "n/a",
        ["officials.cv_skill", "officials.fatigue"],
    ),
    (
        "Official absence, lateness, slow setup",
        "Bernoulli; Gamma(2) delay",
        "Rare binary outcomes; positive skewed delays.",
        "P",
        "Occurrence-frequency test",
        [
            "officials.p_absent",
            "officials.p_late",
            "officials.late_mean_min",
            "officials.setup",
            "officials.recruit_after_s",
            "officials.force_absent",
            "officials.enabled",
            "random_events.absence",
        ],
    ),
    (
        "Voter patience",
        "Gamma(3, mean 25 min)",
        "Right-skewed positive tolerance, the standard in queues with abandonment.",
        "P",
        "Sensitivity on the mean (balk, renege parameters)",
        [
            "agents.balk",
            "agents.renege",
            "agents.stage_patience_gain",
            "agents.decision_model",
            "agents.check_interval_s",
        ],
    ),
    (
        "Civic disposition",
        "Beta(4, 2)",
        "Bounded in [0, 1], mean 0.67.",
        "P",
        "n/a",
        [
            "agents.courtesy",
            "agents.jockey",
            "agents.retry",
            "agents.notice_board",
            "agents.queue_discipline",
        ],
    ),
    (
        "Staffing review",
        "Deterministic rule with hysteresis",
        "A decision rule, not a draw.",
        "P",
        "Hysteresis test",
        ["staffing"],
    ),
    (
        "Messages",
        "Deterministic latency",
        "Communication delay of one tick.",
        "P",
        "Latency test",
        ["communication"],
    ),
    (
        "Incident inter-arrival (stall, booth, surge)",
        "Exponential gaps (Poisson process)",
        "Independent memoryless failures and group arrivals.",
        "P (rates)",
        "Occurrence-count test",
        [
            "random_events.list_stall.rate_per_h",
            "random_events.booth.rate_per_h",
            "random_events.surge.rate_per_h",
        ],
    ),
    (
        "Incident duration",
        "Lognormal (stall), Gamma(3) (booth)",
        "Positive right-skewed repair times.",
        "P",
        "Moments and KS test",
        ["random_events.list_stall", "random_events.booth"],
    ),
    (
        "Surge size",
        "base + Poisson(mean)",
        "Count of a group arriving together.",
        "P",
        "Total voters = n + surge sizes",
        ["random_events.surge"],
    ),
    (
        "Earthquake time and severity",
        "Geometric by minute; Bernoulli(p_strong)",
        "Memoryless hazard; two severity classes.",
        "P",
        "Fires exactly at earthquake_at_min",
        [
            "p_earthquake_per_minute",
            "earthquake_at_min",
            "earthquake_response",
            "closure_minutes",
            "p_return",
            "scheduled_events",
        ],
    ),
    (
        "Earthquake return decision",
        "Logistic utility of stages done, civic, wait, time left",
        "Investment, disposition and cost shape the decision.",
        "P",
        "Monotone in stages done (test)",
        ["earthquake_response.return_model"],
    ),
    (
        "Count and PREP",
        "Gamma / Lognormal durations; Bernoulli faults",
        "Task durations and rare faults.",
        "P; D when fitted",
        "Phase 4",
        ["post_vote", "prep"],
    ),
]

STRUCTURAL = {"priority_tiebreak", "doc_check_stage", "resources", "scheduled_events", "profile"}


def covered_keys() -> set[str]:
    return {k.split(".")[0] for row in REGISTER for k in row[5]}


def markdown() -> str:
    lines = [
        "# Distribution register",
        "",
        "Generated by `python -m electoral.experiments register`. Status: **P** placeholder "
        "(an assumption, covered by the sensitivity analysis), **D** data.",
        "",
        "| Component | Distribution | Justification (mechanism) | Status | Validation |",
        "|---|---|---|---|---|",
    ]
    for comp, dist, why, status, val, _ in REGISTER:
        lines.append(f"| {comp} | {dist} | {why} | {status} | {val} |")
    lines.append("")
    return "\n".join(lines)

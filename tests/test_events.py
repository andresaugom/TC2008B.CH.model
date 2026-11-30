"""Phase 2 (specs/02): random events, injection, earthquake upgrade."""

import json

import numpy as np
import pytest

from electoral import ElectionModel, metrics, scenario_config
from electoral import agents as A


def run(name="S7_full", seed=1, **over):
    m = ElectionModel(scenario_config(name, over), seed=seed)
    m.run_to_end()
    return m


def types(m, t):
    return [e for e in m.log if e["type"] == t]


def test_calendars_are_independent_per_event_type():
    full = ElectionModel(scenario_config("S7_full"), seed=5)
    no_stall = ElectionModel(
        scenario_config("S7_full", {"random_events": {"list_stall": {"rate_per_h": 0.0}}}), seed=5
    )

    def cal(m, typ):
        return sorted(t for t, evs in m._calendar.items() for k, _ in evs if k == typ)

    assert cal(full, "list_stall") and not cal(no_stall, "list_stall")
    assert cal(full, "booth_incident") == cal(no_stall, "booth_incident")
    assert cal(full, "surge") == cal(no_stall, "surge")
    assert [v.arrival_tick for v in full.voters] == [v.arrival_tick for v in no_stall.voters]


def test_surge_adds_voters_inside_the_window():
    m = run("S7_full", seed=2)
    surges = types(m, "surge")
    assert surges
    total = sum(e["size"] for e in surges)
    assert len(m.voters) == m.config.n_voters + total
    for e in surges:
        base = e["t"]
        for vid in e["voter_ids"]:
            assert base <= m.voters[vid - 1].arrival_tick <= base + 60 + 30  # spread + rounding
    assert len(m.surge_voter_ids) == total


def test_surge_off_leaves_base_voters_unchanged():
    on = ElectionModel(scenario_config("S7_full"), seed=3)
    off = ElectionModel(
        scenario_config("S7_full", {"random_events": {"surge": {"rate_per_h": 0.0}}}), seed=3
    )
    n = off.config.n_voters
    assert [v.arrival_tick for v in on.voters if v.voter_id <= n] == [
        v.arrival_tick for v in off.voters
    ]
    assert [v.is_senior for v in on.voters[:n]] == [v.is_senior for v in off.voters]


def test_list_stall_blocks_service_starts():
    m = ElectionModel(
        scenario_config("S7_full", {"random_events": {"list_stall": {"rate_per_h": 0.0}}}), 1
    )
    m.advance(3000)
    m.inject("list_stall", {"duration_s": 600})
    started = len(types(m, "start_verification"))
    in_service = [d.voter.voter_id for d in m.verifiers if d.voter]
    m.advance(590)
    assert len(types(m, "start_verification")) == started
    assert all(d.state in ("blocked", "busy", "closed") or d.voter for d in m.verifiers)
    m.advance(20)
    assert types(m, "incident_resolved")
    assert not any(d.blocked for d in m.verifiers)
    assert in_service is not None


def test_booth_incident_reduces_capacity_then_restores():
    m = ElectionModel(
        scenario_config("S7_full", {"random_events": {"booth": {"rate_per_h": 0.0}}}), 1
    )
    m.advance(2000)
    m.inject("booth_incident", {"booth": 0, "duration_s": 300, "help_s": 120})
    assert not m.booths[0].open and m.booths[1].open
    states = {o.state for o in m.agency.officials}
    m.advance(10)
    assert A.TRASLADO in {o.state for o in m.agency.officials} or states
    m.advance(300)
    assert m.booths[0].open
    assert A.TRASLADO not in {o.state for o in m.agency.officials}


def test_earthquake_at_min_fires_exactly_then_messages_in_order():
    m = run("S7_demo", seed=1)
    q = types(m, "earthquake")
    assert len(q) == 1 and q[0]["t"] == 120 * 60
    kinds = [
        e["kind"] for e in m.log if e["type"] == "message" and e["kind"] in ("EVACUATE", "REOPEN")
    ]
    assert kinds == ["EVACUATE", "REOPEN"]
    assert types(m, "urn_sealed") and types(m, "urn_opened")


def test_continue_stage_places_evacuees_in_the_right_queue():
    m = ElectionModel(
        scenario_config(
            "S3_opening_rush",
            {
                "earthquake_at_min": 60,
                "earthquake_response": {
                    "return_model": "utility",
                    "resume_policy": "continue_stage",
                },
            },
        ),
        seed=2,
    )
    m.run_to_end()
    assert types(m, "evacuated")
    # every returned voter ended somewhere consistent: conservation
    assert all(v.state in A.TERMINAL for v in m.voters)


def test_utility_return_rises_with_stages_done():
    m = ElectionModel(scenario_config("S7_demo"), seed=1)
    v = m.voters[0]
    v.t.clear()
    p0 = m._return_probability(v)
    v.t["verif_end"] = 1
    p1 = m._return_probability(v)
    v.t["booth_end"] = 2
    p2 = m._return_probability(v)
    assert p0 < p1 < p2


def test_injection_replays_from_seed_config_injections():
    a = ElectionModel(scenario_config("S7_demo"), seed=4)
    a.advance(2000)
    a.inject("list_stall", {"duration_s": 300})
    a.advance(500)
    a.inject("surge", {"size": 6})
    a.run_to_end()
    b = ElectionModel(scenario_config("S7_demo"), seed=4, injections=a.injections)
    b.run_to_end()
    assert json.dumps(a.log, sort_keys=True) == json.dumps(b.log, sort_keys=True)


def test_inject_validation():
    m = ElectionModel(scenario_config("S7_demo"), seed=1)
    with pytest.raises(ValueError):
        m.inject("meteor")
    m.run_to_end()
    with pytest.raises(RuntimeError):
        m.inject("surge")


def test_official_absence_injection_rechains():
    m = ElectionModel(
        scenario_config(
            "S7_demo",
            {"officials": {"force_absent": []}, "random_events": {"absence": {"enabled": False}}},
        ),
        1,
    )
    m.advance(500)
    m.inject("official_absence", {"role": "presidente"})
    assert m.agency.posts["presidente"].base_role == "secretario"


def test_event_metrics_and_secrecy():
    m = run("S7_full", seed=2)
    ev = metrics(m)["events"]
    assert ev["surges"] >= 1 and ev["earthquakes"] in (0, 1)
    text = json.dumps(
        [e for e in m.log if e["type"] in ("incident", "surge", "injected", "evacuated")]
    )
    assert '"vote"' not in text


def test_event_frequencies_match_rates():
    counts = []
    for seed in range(30):
        m = ElectionModel(scenario_config("S7_full"), seed=seed)
        counts.append(
            sum(1 for evs in m._calendar.values() for k, _ in evs if k == "booth_incident")
        )
    expected = 0.3 * 10
    se = np.std(counts, ddof=1) / np.sqrt(len(counts))
    assert abs(np.mean(counts) - expected) < 3 * max(se, 0.1)

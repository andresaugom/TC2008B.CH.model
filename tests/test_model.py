import numpy as np
import pytest

from electoral import Config, ElectionModel, metrics, scenario_config
from electoral import agents as A


def run(name="S3_opening_rush", seed=1, **overrides):
    m = ElectionModel(scenario_config(name, overrides), seed=seed)
    m.run_to_end()
    return m


def test_deterministic_for_same_seed_and_seed_matters():
    assert run(seed=7).log == run(seed=7).log
    assert run(seed=7).log != run(seed=8).log


def test_streams_are_independent():
    # Changing the voting probability must not reshuffle arrivals or service times
    a, b = run(seed=3), run(seed=3, p_vote_A=0.9)
    assert [v.arrival_tick for v in a.voters] == [v.arrival_tick for v in b.voters]
    strip = lambda m: [{k: v for k, v in e.items()} for e in m.log]  # noqa: E731
    assert strip(a) == strip(b)  # votes never enter the log, so the whole log is identical


def test_voters_are_conserved_and_all_terminal():
    m = run()
    c = m.counters()
    assert c["arrived"] == m.config.n_voters
    assert c["voted"] + c["abandoned"] + c["invalid"] == c["arrived"]
    assert not m.inside() and m.finished and not m.running
    assert sum(m.tally().values()) == c["voted"]


def test_conservation_at_every_step():
    m = ElectionModel(scenario_config("S3_opening_rush"), seed=2)
    while not m.finished:
        m.advance(97)
        c = m.counters()
        assert c["arrived"] == c["voted"] + c["abandoned"] + c["invalid"] + len(m.inside())


def test_log_is_gapless_and_time_never_goes_backward():
    m = run()
    assert [e["seq"] for e in m.log] == list(range(1, len(m.log) + 1))
    assert all(a["t"] <= b["t"] for a, b in zip(m.log, m.log[1:], strict=False))
    assert sum(1 for e in m.log if e["type"] == "close") == 1


def test_events_since_never_misses():
    m = ElectionModel(scenario_config("S1_flat_day"), seed=3)
    seen, seq = list(m.events_since(0)), m.last_seq
    while not m.finished:
        m.advance(30)
        seen += m.events_since(seq)
        seq = m.last_seq
    assert seen == m.log


def test_event_types_are_the_documented_ones():
    allowed = {
        "arrival",
        "collision_resolved",
        "abandon",
        "start_verification",
        "end_verification",
        "invalid_document",
        "start_booth",
        "end_booth",
        "start_urn",
        "end_urn",
        "exit",
        "close",
    }
    assert {e["type"] for e in run().log} <= allowed


def test_no_resource_serves_more_than_its_capacity_and_nobody_is_in_two_places():
    m = ElectionModel(scenario_config("S0_baseline"), seed=5)
    while not m.finished:
        m.advance(31)
        s = m.snapshot()
        busy = [r["voter"] for g in s["resources"].values() for r in g if r["voter"]]
        queued = [i for q in s["queues"].values() for i in q]
        assert len(set(busy + queued)) == len(busy + queued)
        assert len(s["resources"]["verifiers"]) == 3 and len(s["resources"]["booths"]) == 2


def test_ballot_secrecy():
    m = run()
    text = repr(m.log) + repr(m.snapshot())
    assert "vote" not in text.replace("voted", "").replace("voter", "")
    assert all("vote" not in v for v in m.snapshot()["voters"])


def test_tally_hidden_until_the_station_finishes():
    m = ElectionModel(scenario_config("S1_flat_day"), seed=1)
    m.advance(3600 * 5)
    assert not m.finished and metrics(m)["result"] == {"revealed": False}
    m.run_to_end()
    r = metrics(m)["result"]
    assert r["revealed"] and r["n"] == sum(m.tally().values())


def test_estimator_recovers_the_true_probability():
    ps = []
    for seed in range(6):
        m = run(seed=seed, p_vote_A=0.7, n_voters=400, abandonment={"probabilities": [0, 0, 0]})
        r = metrics(m)["result"]
        lo, hi = r["ci95"]
        ps.append(r["p_hat"])
        assert r["se"] == pytest.approx((r["p_hat"] * (1 - r["p_hat"]) / r["n"]) ** 0.5)
    assert np.mean(ps) == pytest.approx(0.7, abs=0.03)


def test_littles_law_is_exact_for_the_discrete_queue():
    for name in ("S0_baseline", "S3_opening_rush"):
        little = metrics(run(name))["little"]
        for stage in little.values():
            assert stage["abs_error"] < 1e-9


def test_utilization_is_a_fraction_and_urn_saturates_in_baseline():
    u = metrics(run("S0_baseline"))["utilization"]
    assert all(0 <= x <= 1 for x in u.values())
    assert u["urn"] > 0.95  # the saturation warning of 5.3
    assert metrics(run("S1_flat_day"))["utilization"]["urn"] < 0.2


def test_baseline_urn_overruns_and_ballot_deposit_does_not():
    assert metrics(run("S0_baseline"))["overrun_s"] > 3600
    assert metrics(run("S4_beta_profile", seed=1))["overrun_s"] < 3600


# --- arrivals and collisions


def test_interarrival_baseline_can_never_collide():
    m = run("S0_baseline", seed=4)
    assert m.collision_groups == 0
    assert not any(e["type"] == "collision_resolved" for e in m.log)


def test_arrivals_stay_inside_the_window_and_are_quantized():
    for name in ("S1_flat_day", "S2_midday_peak", "S3_opening_rush", "S4_beta_profile"):
        m = ElectionModel(scenario_config(name), seed=6)
        ticks = [v.arrival_tick for v in m.voters]
        assert min(ticks) >= 0 and max(ticks) <= m.config.open_s
        assert all(t % 60 == 0 for t in ticks)


def test_resolution_controls_collisions():
    fine = ElectionModel(scenario_config("S1_flat_day", {"arrival_resolution_s": 1}), seed=1)
    coarse = ElectionModel(scenario_config("S1_flat_day"), seed=1)
    count = lambda m: sum(len(g) - 1 for g in m._arrivals.values())  # noqa: E731
    assert count(fine) < 3 < count(coarse)


def test_priority_order_within_a_collision():
    m = ElectionModel(
        Config.from_dict(
            {
                "n_voters": 120,
                "arrival_resolution_s": 3600,
                "p_senior": 0.4,
                "p_mobility_limited": 0.2,
                "p_pregnant": 0.2,
                "p_infant": 0.2,
                "p_official": 0.2,
            }
        ),
        seed=2,
    )
    m.run_to_end()
    by_id = {v.voter_id: v for v in m.voters}
    resolved = [e for e in m.log if e["type"] == "collision_resolved"]
    assert resolved
    for e in resolved:
        keys = [by_id[i].priority_key() for i in e["voter_ids"]]
        assert keys == sorted(keys)
    first = resolved[0]["voter_ids"]
    assert any(by_id[i].is_senior for i in first)
    assert by_id[first[0]].is_senior  # seniors are admitted before everybody else


def test_priority_attributes_start_with_senior_then_mobility():
    assert A.PRIORITY_ATTRIBUTES[:2] == ("is_senior", "mobility_limited")
    assert len(A.PRIORITY_ATTRIBUTES) == 5  # 2 from the lecture + 3 proposed


def test_tiebreak_by_id():
    m = ElectionModel(
        Config.from_dict(
            {
                "n_voters": 60,
                "arrival_resolution_s": 7200,
                "p_senior": 0,
                "p_mobility_limited": 0,
                "p_pregnant": 0,
                "p_infant": 0,
                "p_official": 0,
                "priority_tiebreak": "id",
            }
        ),
        seed=1,
    )
    m.run_to_end()
    for e in (e for e in m.log if e["type"] == "collision_resolved"):
        assert e["voter_ids"] == sorted(e["voter_ids"])


# --- stages


def test_verification_stage_document_check_skips_the_booth():
    m = run(doc_check_stage="verification", p_doc_valid=0.5)
    invalid = [v for v in m.voters if v.state == A.DOCUMENTO_INVALIDO]
    assert invalid and all("booth_start" not in v.t for v in invalid)


def test_random_free_verifier_choice_uses_all_verifiers():
    m = run(resources={"verifiers": {"choice": "random_free"}})
    assert {e["resource"] for e in m.log if e["type"] == "start_verification"} == {0, 1, 2}


def test_abandonment_probability_follows_the_rule():
    m = run(abandonment={"probabilities": [1, 1, 1]})
    assert m.counters()["voted"] == 0 and m.counters()["abandoned"] == 200
    m = run(abandonment={"probabilities": [0, 0, 0]})
    assert m.counters()["abandoned"] == 0
    m = run(
        abandonment={"rule": "queue_absolute", "thresholds": [0, 0], "probabilities": [0, 0, 1]}
    )
    assert m.counters()["voted"] == 0


def test_more_staff_means_less_waiting():
    few = metrics(run("S3_opening_rush", resources={"verifiers": {"count": 1}}))
    many = metrics(run("S3_opening_rush", resources={"verifiers": {"count": 5}}))
    assert many["wait_s"]["verification"]["mean"] < few["wait_s"]["verification"]["mean"]


def test_snapshot_shape_and_locations():
    m = ElectionModel(scenario_config("S3_opening_rush"), seed=1)
    m.advance(3 * 3600)
    s = m.snapshot()
    assert set(s) == {
        "clock_s",
        "open",
        "finished",
        "seq",
        "queues",
        "resources",
        "voters",
        "counters",
        "station_open",
    }
    assert s["clock_s"] == 3 * 3600 and s["open"] and s["seq"] == m.last_seq
    for v in s["voters"]:
        assert v["location"]["zone"] in {
            "queue_verification",
            "verifier",
            "queue_booth",
            "booth",
            "queue_urn",
            "urn",
        }
        if v["location"]["zone"].startswith("queue_"):
            q = s["queues"][v["location"]["zone"].removeprefix("queue_")]
            assert q[v["location"]["index"]] == v["id"]


def test_config_validation_and_merging():
    with pytest.raises(ValueError):
        Config.from_dict({"nope": 1})
    with pytest.raises(ValueError):
        Config.from_dict({"p_senior": 2})
    with pytest.raises(ValueError):
        Config.from_dict(
            {"arrivals": {"mode": "instants", "dist": "gamma", "params": {"alpha": -1}}}
        )
    with pytest.raises(ValueError):
        Config.from_dict({"resources": {"chairs": {"count": 1}}})
    c = Config.from_dict({"resources": {"booths": {"count": 4}}})
    assert c.resources["booths"]["count"] == 4 and c.resources["verifiers"]["count"] == 3
    assert Config.from_dict(c.to_dict()) == c  # round trip


# --- earthquake (external event, at most one per run)


def quake_run(seed=2, **overrides):
    return run("S6_earthquake", seed=seed, **overrides)


BUSY = {
    "arrivals": {"mode": "instants", "dist": "uniform"},
    "p_earthquake_per_minute": 0.01,
    "n_voters": 300,
}


def busy_quake(**overrides):
    """First seed whose earthquake finds people inside the station."""
    for seed in range(1, 30):
        m = ElectionModel(scenario_config("S6_earthquake", {**BUSY, **overrides}), seed=seed)
        m.run_to_end()
        if any(e["type"] == "evacuated" for e in m.log):
            return seed, m
    raise AssertionError("no earthquake with evacuees in 30 seeds")


def test_earthquake_is_off_by_default_and_on_in_s6():
    assert not any(e["type"] == "earthquake" for e in run().log)
    assert any(e["type"] == "earthquake" for e in quake_run().log)


def test_earthquake_happens_at_most_once_and_closes_the_station_for_the_configured_time():
    for seed in range(8):
        log = quake_run(seed=seed, p_earthquake_per_minute=0.05).log
        quakes = [e for e in log if e["type"] == "earthquake"]
        reopen = [e for e in log if e["type"] == "station_reopened"]
        assert len(quakes) == len(reopen) == 1
        assert reopen[0]["t"] - quakes[0]["t"] == 20 * 60


def test_evacuation_empties_the_station_and_every_evacuee_is_accounted_for():
    seed, m = busy_quake()
    quake = next(e for e in m.log if e["type"] == "earthquake")
    evac = [e for e in m.log if e["type"] == "evacuated"]
    assert sorted(e["voter_id"] for e in evac) == sorted(quake["affected_voters"])
    assert all(e["t"] == quake["t"] for e in evac)
    # the whole station is empty at the instant of the earthquake and during the closure
    replay = ElectionModel(scenario_config("S6_earthquake", BUSY), seed=seed)
    replay.advance(quake["t"] - 1)
    assert replay.snapshot()["voters"]
    replay.advance(1)
    s = replay.snapshot()
    assert not s["station_open"] and s["voters"] == []
    assert all(r["voter"] is None for g in s["resources"].values() for r in g)
    assert not any(s["queues"].values())
    replay.advance(20 * 60 - 1)  # nobody is inside while the station is closed
    assert replay.snapshot()["voters"] == []


def test_voters_arriving_while_closed_are_turned_away():
    m = quake_run(p_earthquake_per_minute=0.05, n_voters=300)
    closed = [e for e in m.log if e["type"] == "abandon" and e.get("reason") == "closed"]
    quake = next(e for e in m.log if e["type"] == "earthquake")
    assert all(quake["t"] <= e["t"] < quake["t"] + 20 * 60 for e in closed)
    assert closed


def test_voters_are_conserved_with_an_earthquake_and_everyone_ends_terminal():
    for seed in range(6):
        m = quake_run(seed=seed, p_earthquake_per_minute=0.05)
        c = m.counters()
        assert m.finished and not m.inside()
        assert (
            c["arrived"] == c["voted"] + c["abandoned"] + c["invalid"] + c["abandoned_earthquake"]
        )
        assert sum(m.tally().values()) == c["voted"]  # voided votes are not counted
        assert all(v.state in A.TERMINAL for v in m.voters)


def test_evacuees_who_return_can_still_vote_and_return_probability_is_respected():
    _, m = busy_quake(p_return=1.0)
    evac = [e for e in m.log if e["type"] == "evacuated"]
    assert all(e["will_return"] for e in evac)
    assert sum(1 for e in m.log if e["type"] == "return") == len(evac)
    assert any(v.evacuated and v.state == A.FINALIZADO for v in m.voters)
    _, m = busy_quake(p_return=0.0)
    assert all(not e["will_return"] for e in m.log if e["type"] == "evacuated")
    assert not any(e["type"] == "return" for e in m.log)


def test_littles_law_holds_with_an_earthquake():
    for seed in range(4):
        little = metrics(quake_run(seed=seed, p_earthquake_per_minute=0.05))["little"]
        assert all(s["abs_error"] < 1e-9 for s in little.values())


def test_earthquake_does_not_reshuffle_arrivals_or_attributes():
    a, b = run("S3_opening_rush", seed=3), quake_run(seed=3, p_earthquake_per_minute=0.05)
    assert [v.arrival_tick for v in a.voters] == [v.arrival_tick for v in b.voters]
    assert [v.is_senior for v in a.voters] == [v.is_senior for v in b.voters]


def test_secrecy_holds_for_voided_votes():
    m = quake_run(p_earthquake_per_minute=0.05)
    assert "vote" not in repr(m.log).replace("voted", "").replace("voter", "")

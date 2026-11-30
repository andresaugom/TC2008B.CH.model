"""Phase 4 (specs/04): closing, count, acta and PREP."""

import json

from electoral import ElectionModel, metrics, scenario_config
from electoral import agents as A


def run(seed=1, scenario="S7_demo", pv=None, prep=None, **over):
    over = {"post_vote": {"enabled": True, **(pv or {})}, "prep": prep or {}, **over}
    m = ElectionModel(scenario_config(scenario, over), seed=seed)
    m.run_to_end()
    return m


def ev(m, t):
    return [e for e in m.log if e["type"] == t]


def test_phase_order_and_done_after_publication():
    m = run()
    phases = [e["phase"] for e in ev(m, "phase")]
    assert phases == ["voting", "closing", "counting", "acta", "prep", "done"]
    assert m.finished and m.phase == "done"
    pub = ev(m, "prep_published")[0]
    assert ev(m, "phase")[-1]["seq"] > pub["seq"]
    assert all(v.state in A.TERMINAL for v in m.voters)


def test_disabled_by_default_finishes_after_last_vote():
    m = ElectionModel(scenario_config("S7_demo", {"post_vote": {"enabled": False}}), seed=1)
    m.run_to_end()
    assert not ev(m, "phase") and m.post is None and "post_vote" not in metrics(m)


def test_count_matches_ballots_even_after_recount():
    for pv in ({"p_discrepancy": 0.0}, {"p_discrepancy": 1.0}):
        m = run(pv=pv)
        c = ev(m, "counting_done")[0]
        voted = sum(1 for v in m.voters if v.state == A.FINALIZADO)
        assert c["votes_a"] + c["votes_b"] == c["ballots"] == voted
        assert bool(ev(m, "recount")) == (pv["p_discrepancy"] == 1.0)
    assert ev(m, "recount")[0]["n"] == 1


def test_tally_revealed_only_at_end_of_counting():
    m = ElectionModel(scenario_config("S7_demo", {"post_vote": {"enabled": True}}), seed=1)
    while m.phase != "counting":
        m.step()
    assert metrics(m)["result"] == {"revealed": False}
    assert "true" not in metrics(m)["post_vote"]
    while m.phase == "counting":
        m.step()
    assert metrics(m)["result"]["revealed"]


def test_prep_failures_are_capped_and_fall_back_to_catd():
    m = run(prep={"p_prep_fail": 1.0})
    assert len(ev(m, "prep_failure")) == 4
    pm = metrics(m)["post_vote"]
    assert pm["prep_fallback_catd"] and pm["prep_attempts"] == 5
    ok = run(prep={"p_prep_fail": 0.0})
    assert not ev(ok, "prep_failure") and metrics(ok)["post_vote"]["prep_attempts"] == 1


def test_prep_delay_is_publication_minus_closing_and_stages_are_ordered():
    m = run()
    pm = metrics(m)["post_vote"]
    pub = ev(m, "prep_published")[0]
    closing = ev(m, "closing_declared")[0]["t"]
    assert pm["prep_delay_s"] == pub["t"] - closing == pub["publication_s"]
    stages = [e["stage"] for e in ev(m, "prep_stage")]
    assert stages[0] == "digitize" and stages[-1] == "verify_publish"
    ts = [e["t"] for e in ev(m, "prep_stage")]
    assert ts == sorted(ts) and pm["reception_s"] <= pm["prep_delay_s"]


def test_acta_equals_true_without_transcription_error():
    m = run(pv={"p_transcribe": 0.0})
    pm = metrics(m)["post_vote"]
    assert pm["acta"] == pm["true"] == pm["published"] and not ev(m, "acta_error")


def test_transcription_error_detected_or_published():
    seen = set()
    for seed in range(1, 25):
        m = run(seed=seed, pv={"p_transcribe": 1.0})
        pm = metrics(m)["post_vote"]
        e = ev(m, "acta_error")[0]
        assert pm["acta"] != pm["true"] or pm["acta"]["A"] == 0 or pm["acta"]["B"] == 0
        if e["detected"]:
            assert pm["published"] == pm["true"]
        else:
            assert pm["published"] == pm["acta"]
        seen.add(e["detected"])
    assert seen == {True, False}


def test_post_vote_is_deterministic_and_has_no_secrecy_leak():
    a, b = run(seed=3), run(seed=3)
    assert json.dumps(a.log, sort_keys=True) == json.dumps(b.log, sort_keys=True)
    agg = [e for e in a.log if e["type"] in ("counting_done", "acta_signed", "prep_published")]
    assert agg and all(e["voter_id"] is None for e in agg)
    assert not any(k in e for e in agg for k in ("voter_ids", "votes", "vote"))


def test_voting_indicators_are_unchanged_by_the_post_vote_phases():
    on = run(seed=2)
    off = ElectionModel(scenario_config("S7_demo", {"post_vote": {"enabled": False}}), seed=2)
    off.run_to_end()
    mo, mf = metrics(on), metrics(off)
    assert mo["counts"] == mf["counts"] and mo["queues"] == mf["queues"]
    assert mo["throughput"]["voted_per_hour"] == mf["throughput"]["voted_per_hour"]


def test_earthquake_during_count_pauses_the_tasks():
    m = ElectionModel(scenario_config("S7_demo", {"post_vote": {"enabled": True}}), seed=1)
    while m.phase != "counting":
        m.step()
    m.advance(60)
    before = m.post.timeline[0][0]
    m.inject("earthquake")
    assert m.post.timeline[0][0] > before
    m.run_to_end()
    assert m.phase == "done"


def test_officials_post_vote_states():
    m = run()
    states = {e["state"] for e in ev(m, "official_state")}
    assert {A.ESCRUTINIO, A.ACTA, A.ENTREGA, A.FIN} <= states

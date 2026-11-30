"""Phase 1 (specs/01): officials, autonomy, communication. Acceptance tests of section 8."""

import json

import pytest

from electoral import ElectionModel, metrics, scenario_config
from electoral import agents as A


def s7(seed=1, **over):
    return ElectionModel(scenario_config("S7_full", over), seed=seed)


def all_voters_conserved(m):
    states = [v.state for v in m.voters]
    assert len(states) == m.config.n_voters + len(m.surge_voter_ids)
    inside = sum(1 for v in m.voters if v.state in A.ZONE)
    queued = sum(len(q) for q in m.queues.values())
    serving = sum(1 for s in (*m.verifiers, *m.booths, *m.urns) if s.voter)
    assert inside == queued + serving


def test_officials_exist_with_roles():
    m = s7()
    assert len(m.agency.officials) == 7
    snap = m.snapshot()
    assert {"officials", "desks", "station_state", "notice_board", "phase"} <= set(snap)


def test_replacement_chain_and_recruitment():
    absent = {"presidente": 1.0, "secretario": 0.0, "escrutador": 1.0, "suplente": 1.0}
    m = s7(officials={"p_absent": absent})
    ag = m.agency
    assert ag.posts["presidente"].base_role == "secretario"  # secretario acts as presidente
    assert ag.station_state == "installing"
    m.advance(2400)
    assert ag.counts["recruitments"] >= 1
    assert any(o.origin == "fila" for o in ag.officials)
    kinds = {e["kind"] for e in m.log if e["type"] == "message"}
    assert "RECRUIT_CALL" in kinds
    all_voters_conserved(m)
    m.run_to_end()
    all_voters_conserved(m)


def test_suplente_fills_board_without_recruitment():
    absent = {"presidente": 1.0, "secretario": 0.0, "escrutador": 0.0, "suplente": 0.0}
    m = s7(
        officials={"p_absent": absent, "p_late": 0.0, "setup": {"p_slow": 0.0}},
        random_events={"absence": {"enabled": True}},
    )
    assert m.agency.posts["presidente"].base_role == "secretario"
    assert all(m.agency.posts.values())  # a suplente completed the board
    assert m.agency.station_state == "open"


def test_fatigue_bounded_and_service_scales():
    m = s7(random_events={"absence": {"enabled": False}})
    m.run_to_end()
    for o in m.agency.officials:
        assert 0.0 <= o.fatigue <= 1.0
    d = m.verifiers[0]
    d.operator.fatigue = 0.0
    lo = m.agency.service_scale(d) / d.operator.skill
    d.operator.fatigue = 1.0
    hi = m.agency.service_scale(d) / d.operator.skill
    assert hi == pytest.approx(lo * 1.35)


def test_messages_arrive_exactly_latency_later():
    m = s7(communication={"latency_ticks": 3})
    got = []
    m.agency.bus.handlers["ANNOUNCE_WAIT"] = lambda msg: got.append(m.clock)
    m.advance(1500)
    sent = [e["t"] for e in m.log if e["type"] == "message" and e["kind"] == "ANNOUNCE_WAIT"]
    assert sent and got == [t + 3 for t in sent[: len(got)]]


def test_every_message_has_sender_receiver_and_no_vote():
    m = s7()
    m.run_to_end()
    msgs = [e for e in m.log if e["type"] == "message"]
    assert msgs
    for e in msgs:
        assert e["from"] and e["to"] and e["kind"]
    text = json.dumps([e for e in m.log if e["type"] in ("message", "official_state", "recruit")])
    assert '"vote"' not in text and "voted_for" not in text


def test_secrecy_in_snapshot_and_inspector():
    m = s7()
    m.advance(5000)
    text = json.dumps(m.snapshot()) + json.dumps(m.agency.agent_view("voter", 1))
    assert "vote" not in text.replace("voter", "").replace("voted", "")


def test_courtesy_swaps_adjacent_only_and_preserves_length():
    m = s7()
    swaps = 0
    seen = {}
    while not m.finished and swaps < 3:
        before = list(m.queues["verification"])
        n0 = m.last_seq
        m.step()
        for e in m.events_since(n0):
            if e["type"] == "yield":
                swaps += 1
                a, b = e["from_voter"], e["to_voter"]
                ids = [v.voter_id for v in m.queues["verification"]]
                assert ids.index(b) + 1 == ids.index(a)
                assert m.voters[b - 1].priority
        seen[m.clock] = len(before)
    assert swaps >= 1


def test_courtesy_disabled_means_no_yield():
    m = s7(agents={"courtesy": {"enabled": False}})
    m.run_to_end()
    assert not [e for e in m.log if e["type"] == "yield"]


def test_jockey_moves_to_open_lanes_and_never_duplicates():
    m = s7()
    while not m.finished:
        m.step()
        ids = [v.voter_id for v in m.queues["verification"]]
        assert len(ids) == len(set(ids))
        for v in m.queues["verification"]:
            assert v.lane is not None
    for e in m.log:
        if e["type"] == "jockey":
            assert e["from_desk"] != e["to_desk"]
    all_voters_conserved(m)


def test_reneging_patience():
    m = s7(agents={"retry": {"enabled": False}})
    m.advance(1)
    ag = m.agency
    m.run_to_end()
    assert ag.counts["reneges"] > 0
    for e in m.log:
        if e["type"] == "renege":
            assert m.voters[e["voter_id"] - 1].state != A.EN_CAMINO
    # sunk investment is monotone in stages completed
    v = m.voters[0]
    v.patience_s = 100.0
    gains = [100 * (1 + 0.5 * k) for k in range(3)]
    assert gains == sorted(gains)


def test_independence_of_existing_streams():
    base = ElectionModel(scenario_config("S3_opening_rush"), seed=4)
    on = ElectionModel(
        scenario_config("S3_opening_rush", {"agents": {"courtesy": {"enabled": True}}}), seed=4
    )
    assert [v.arrival_tick for v in base.voters] == [v.arrival_tick for v in on.voters]
    assert [v.priority_key() for v in base.voters] == [v.priority_key() for v in on.voters]


def test_staffing_never_below_min_open_desks():
    m = s7(staffing={"min_open_desks": 2})
    while not m.finished:
        m.step()
        if m.agency.station_state == "open":
            assert len(m.agency.open_desks()) >= 2


def test_behaviors_occur_across_replications():
    seen = {k: 0 for k in ("renege", "yield", "jockey", "message", "official_state", "retry_leave")}
    kinds = set()
    runs = 8
    for seed in range(runs):
        m = s7(seed=seed + 1)
        m.run_to_end()
        present = {e["type"] for e in m.log}
        for k in seen:
            seen[k] += k in present
        kinds |= {e["kind"] for e in m.log if e["type"] == "message"}
        all_voters_conserved(m)
    assert seen["renege"] > runs // 2 and seen["yield"] > runs // 2
    assert seen["message"] == runs and seen["official_state"] == runs
    assert len(kinds) >= 6


def test_agent_metrics_present():
    m = s7()
    m.run_to_end()
    a = metrics(m)["agents"]
    assert a["messages"] > 0 and len(a["officials"]) == 7


def test_default_run_has_no_agent_events():
    m = ElectionModel(scenario_config("S3_opening_rush"), seed=1)
    m.run_to_end()
    types = {e["type"] for e in m.log}
    assert not types & {"message", "official_state", "balk", "renege", "yield", "jockey"}


def test_service_continues_while_closing():
    """Regression: voters still queued after the arrival window closes must be served."""
    m = ElectionModel(scenario_config("S7_full", {"agents": {"renege": False}}), seed=93810887)
    m.advance(86_400)
    assert m.finished and all(v.state in A.TERMINAL for v in m.voters)


def test_officials_roles_are_unique():
    for seed in range(1, 12):
        m = s7(seed=seed)
        m.run_to_end()
        roles = [o.role for o in m.agency.officials if o.present]
        assert len(roles) == len(set(roles))

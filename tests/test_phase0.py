"""Phase 0 plumbing (specs/00-INDEX.md): flags default off, new streams, golden compatibility."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from electoral import Config, ElectionModel, scenario_config

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_event_hashes.json").read_text())


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_default_event_log_matches_golden(key):
    scenario, seed = key.split(":")
    m = ElectionModel(scenario_config(scenario), seed=int(seed))
    m.advance(40000)
    digest = hashlib.sha256(json.dumps(m.events_since(0), sort_keys=True).encode()).hexdigest()
    assert digest == GOLDEN[key]


def test_new_sections_default_off():
    c = Config.from_dict()
    assert not c.officials["enabled"] and not c.communication["enabled"]
    assert not c.staffing["adaptive"] and not c.post_vote["enabled"]
    assert c.agents["decision_model"] == "queue_step" and c.agents["queue_discipline"] == "shared"


def test_nested_merge_is_key_by_key():
    c = Config.from_dict({"agents": {"courtesy": {"enabled": True}}})
    assert c.agents["courtesy"] == {"enabled": True, "y_max": 0.5, "decline_p": 0.1}
    assert c.agents["jockey"]["delta"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"agents": {"nope": 1}},
        {"agents": {"courtesy": {"zzz": 1}}},
        {"officials": {"p_late": 2}},
        {"agents": {"decision_model": "x"}},
        {"agents": {"jockey": {"enabled": True}}},  # needs per_desk
        {"staffing": {"min_open_desks": 5, "max_open_desks": 3}},
        {"communication": {"latency_ticks": 0}},
        {"earthquake_response": {"return_model": "x"}},
        {"officials": "yes"},
    ],
)
def test_bad_feature_config_rejected(bad):
    with pytest.raises(ValueError):
        Config.from_dict(bad)


def test_feature_config_round_trips():
    c = Config.from_dict({"agents": {"queue_discipline": "per_desk", "jockey": {"enabled": True}}})
    assert Config.from_dict(c.to_dict()) == c


def test_new_streams_exist_and_are_independent():
    m = ElectionModel(Config.from_dict(), seed=7)
    new = [
        m.rng_voters_agency,
        m.rng_officials,
        m.rng_deliberation,
        m.rng_event_absence,
        m.rng_event_stall,
        m.rng_event_booth,
        m.rng_event_surge,
        m.rng_event_quake,
    ]
    first = [float(r.random()) for r in new]
    assert len(set(first)) == len(first)
    five = np.random.SeedSequence(7).spawn(5)
    more = np.random.SeedSequence(7).spawn(13)
    for a, b in zip(five, more[:5], strict=True):  # growing n leaves the first children identical
        assert np.random.default_rng(a).random() == np.random.default_rng(b).random()

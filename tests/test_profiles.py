"""Phase 5 (specs/03): multi-party votes, profiles, build/fit tools, validation card.

The profile and CSV used here are SYNTHETIC fixtures made for the tests; no real casilla data
is in the repository.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from electoral import Config, ElectionModel, metrics, profiles, scenario_config
from electoral.validation import validation_card

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import build_profile  # noqa: E402
import fit_prep_delay  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "prep_fixture.csv"
COLUMNS = {**build_profile.load_columns(), "confirmed_by_human": True}


def synthetic_profile(pid="demo", n=120):
    shares = {"A": 0.45, "B": 0.35, "OTROS": 0.20}
    return {
        "id": pid,
        "source": {"dataset": "SYNTHETIC fixture", "synthetic": True},
        "config": {"n_voters": n, "parties": list(shares), "vote_shares": shares, "p_null": 0.04},
        "validation_targets": {
            "turnout": 0.6,
            "null_rate": 0.04,
            "vote_shares": shares,
            "lista_nominal": 200,
        },
        "assumed": ["arrival profile", "service times"],
    }


@pytest.fixture
def pdir(tmp_path):
    (tmp_path / "demo.json").write_text(json.dumps(synthetic_profile()))
    return tmp_path


def test_multi_party_draws_converge_to_shares_and_null():
    cfg = Config.from_dict(
        {
            "n_voters": 20000,
            "parties": ["A", "B", "C"],
            "vote_shares": {"A": 0.5, "B": 0.3, "C": 0.2},
            "p_null": 0.05,
            "arrivals": {"mode": "instants", "dist": "uniform"},
        }
    )
    m = ElectionModel(cfg, seed=1)
    votes = []
    for _ in range(20000):
        votes.append(m.cast_vote(m.rng_decisions))
    v = np.array(votes)
    assert abs((v == m.NULL_VOTE).mean() - 0.05) < 0.01
    valid = v[v != m.NULL_VOTE]
    counts = np.bincount(valid, minlength=3)
    chi = stats.chisquare(counts, len(valid) * np.array([0.5, 0.3, 0.2]))
    assert chi.pvalue > 0.001


def test_two_party_default_still_uses_rng_decisions():
    m = ElectionModel(Config.from_dict(), seed=3)
    state = m.rng_vote.bit_generator.state
    m.cast_vote(m.rng_decisions)
    assert m.rng_vote.bit_generator.state == state  # untouched in the two-party mode


def test_vote_shares_validation():
    for bad in (
        {"vote_shares": {"A": 0.5, "B": 0.6}, "parties": ["A", "B"]},
        {"vote_shares": {"A": 1.0}, "parties": ["A", "B"]},
        {"vote_shares": {"A": 0.5, "B": 0.5, "C": 0.0}, "parties": ["A", "B"]},
        {"p_null": 1.5},
    ):
        with pytest.raises(ValueError):
            Config.from_dict(bad)


def test_multi_party_result_and_secrecy():
    m = ElectionModel(
        scenario_config(
            "S7_demo",
            {
                "parties": ["A", "B", "OTROS"],
                "vote_shares": {"A": 0.5, "B": 0.3, "OTROS": 0.2},
                "p_null": 0.04,
            },
        ),
        seed=1,
    )
    m.advance(3000)
    assert metrics(m)["result"] == {"revealed": False}
    m.run_to_end()
    r = metrics(m)["result"]
    assert r["multi_party"] and set(r["votes"]) == {"A", "B", "OTROS", "null"}
    assert abs(sum(r["p_hat"].values()) - 1) < 1e-9 and r["winner"] in ("A", "B", "OTROS", None)
    assert all(lo <= hi for lo, hi in r["ci95"].values())
    done = [e for e in m.log if e["type"] == "counting_done"][0]
    assert done["votes"] == r["votes"] and "voter_ids" not in done
    pub = [e for e in m.log if e["type"] == "prep_published"][0]["tally"]
    pm = metrics(m)["post_vote"]
    assert pub == pm["published"]
    if not pm["acta_error"] or pm["acta_error_detected"]:
        assert pub == r["votes"]  # the published tally is the true one


def test_profile_loads_and_reproduces_config_exactly(pdir):
    cfg = scenario_config(profile="demo", profile_dir=pdir)
    assert cfg.n_voters == 120 and cfg.vote_shares == {"A": 0.45, "B": 0.35, "OTROS": 0.20}
    assert cfg.p_null == 0.04 and cfg.profile == "demo" and cfg.officials["enabled"]  # S7_full base
    over = scenario_config("S3_opening_rush", profile="demo", profile_dir=pdir)
    assert over.n_voters == 120 and not over.officials["enabled"]
    assert [p["id"] for p in profiles.list_profiles(pdir)] == ["demo"]


def test_profile_errors(pdir):
    for bad in ("nope", "../etc/passwd", "x/y", ""):
        with pytest.raises(ValueError):
            profiles.load_profile(bad, pdir)
    (pdir / "broken.json").write_text(json.dumps({"id": "broken"}))
    with pytest.raises(ValueError):
        profiles.load_profile("broken", pdir)
    with pytest.raises(ValueError):
        scenario_config("S8_calibrated", profile_dir=pdir)  # no 'calibrated' profile there


def test_s8_calibrated_uses_the_calibrated_profile(pdir):
    (pdir / "calibrated.json").write_text(json.dumps(synthetic_profile("calibrated", 90)))
    cfg = scenario_config("S8_calibrated", profile_dir=pdir)
    assert cfg.n_voters == 90 and cfg.profile == "calibrated"


def read_rows():
    with open(FIXTURE, newline="") as f:
        return list(csv.DictReader(f))


def test_build_profile_succeeds_on_fixture_and_matches_the_row():
    key = dict(state="14", district="1", section="0123", casilla="B1")
    prof = build_profile.build(read_rows(), COLUMNS, key, "SYNTHETIC test", "t1", FIXTURE.name)
    assert prof["config"]["n_voters"] == 330
    assert prof["config"]["vote_shares"]["A"] == pytest.approx(150 / 318)
    assert prof["config"]["p_null"] == pytest.approx(12 / 330)
    assert prof["validation_targets"]["turnout"] == pytest.approx(330 / 520)
    Config.from_dict(prof["config"])  # the profile is a valid config


def test_build_profile_fails_clearly_on_missing_column_and_unknown_casilla():
    rows = [{k: v for k, v in r.items() if k != "NULOS"} for r in read_rows()]
    key = dict(state="14", district="1", section="0123", casilla="B1")
    with pytest.raises(build_profile.ProfileError, match="NULOS"):
        build_profile.build(rows, COLUMNS, key, "x", "t")
    with pytest.raises(build_profile.ProfileError, match="no casilla"):
        build_profile.build(read_rows(), COLUMNS, {**key, "casilla": "Z9"}, "x", "t")


def test_build_profile_cli_refuses_unconfirmed_columns(tmp_path, capsys):
    rc = build_profile.main(
        [
            "--csv",
            str(FIXTURE),
            "--state",
            "14",
            "--district",
            "1",
            "--section",
            "0123",
            "--casilla",
            "B1",
            "--election",
            "x",
            "--id",
            "t",
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 2 and "confirmed_by_human" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))


def test_fit_recovers_known_lognormal():
    x = np.random.default_rng(5).lognormal(np.log(12.0), 0.5, 4000)
    res = fit_prep_delay.fit(x)
    assert res["best"] == "lognormal"
    assert res["lognormal"]["median_min"] == pytest.approx(12.0, rel=0.05)
    assert res["lognormal"]["sigma"] == pytest.approx(0.5, rel=0.05)
    with pytest.raises(ValueError):
        fit_prep_delay.fit(x[:10])


def test_validation_card_has_every_row_and_booleans(pdir):
    cfg = scenario_config(profile="demo", profile_dir=pdir)
    card = validation_card(
        "demo", cfg, reps=4, seed=1, profile_dir=pdir, fit_path=pdir / "none.json"
    )
    names = [r["quantity"] for r in card["rows"]]
    assert names[:2] == ["votes cast", "null-vote rate"]
    assert {"vote share A", "vote share B", "vote share OTROS", "turnout"} <= set(names)
    for r in card["rows"]:
        if r["simulated"] is not None:
            assert isinstance(r["within_ci"], bool)
    prep = card["rows"][-1]
    assert prep["quantity"].startswith("PREP delay") and prep["within_ci"] is None  # no fit
    assert "queue waits" in card["not_validated"]


def test_profile_absent_leaves_baseline_unchanged():
    a = ElectionModel(scenario_config("S3_opening_rush"), seed=2)
    a.run_to_end()
    b = ElectionModel(scenario_config("S3_opening_rush", profile=None), seed=2)
    b.run_to_end()
    assert a.log == b.log

"""Phase 3 (specs/05): experiments, register, determinism. Small fixtures only."""

import json

from electoral import study
from electoral.config import Config
from electoral.register import REGISTER, STRUCTURAL, covered_keys, markdown


def test_ablate_off_in_both_arms_is_exactly_zero():
    noop = {"nothing": {}}  # the switch changes nothing: both arms identical
    t = study.ablate(noop, "S7_demo", reps=3, seed=1, workers=1)
    for o in t["switches"]["nothing"]["outcomes"].values():
        assert o["mean"] == 0 and o["ci95"] == [0.0, 0.0] and not o["significant"]


def test_ablate_is_deterministic_and_pairs_by_seed():
    sw = {"surge": study.EVENT_SWITCHES["surge"]}
    a = study.ablate(sw, "S7_full", reps=3, seed=2, workers=1)
    b = study.ablate(sw, "S7_full", reps=3, seed=2, workers=1)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a["switches"]["surge"]["outcomes"]) == set(study.OUTCOMES)


def test_disabling_surges_changes_the_voter_count():
    seeds = study.seeds_for(3, 1)
    full = study.run_arm(study.make_config("S7_full"), seeds, 1)
    off = study.run_arm(study.make_config("S7_full", study.EVENT_SWITCHES["surge"]), seeds, 1)
    assert all(o["events_surge_voters"] == 0 for o in off)
    assert any(f["events_surge_voters"] > 0 for f in full)


def test_policies_small():
    res = study.policies(reps=3, seed=1, workers=1)
    assert set(res["policies"]) == set(study.POLICIES)
    assert "utility+continue" in res["vs_coin_restart"]


def test_register_covers_every_config_key():
    keys = set(Config.from_dict().to_dict())
    missing = keys - covered_keys() - STRUCTURAL
    assert not missing, f"unregistered config keys: {sorted(missing)}"
    assert len(REGISTER) >= 15 and "Gamma" in markdown()


def test_cli_register_and_replicate(tmp_path, monkeypatch):
    from electoral.experiments import main

    monkeypatch.chdir(tmp_path)
    assert main(["register"]) == 0
    assert (tmp_path / "docs" / "distributions.md").read_text().startswith("# Distribution")
    assert (
        main(
            [
                "replicate",
                "--scenario",
                "S3_opening_rush",
                "--reps",
                "3",
                "--workers",
                "1",
                "--out",
                str(tmp_path / "r"),
            ]
        )
        == 0
    )
    data = json.loads((tmp_path / "r" / "replicate_S3_opening_rush.json").read_text())
    assert data["metrics"]["rate_voted"]["n"] == 3

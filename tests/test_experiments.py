import pytest

from electoral import SCENARIOS, run_replications, scenario_config
from electoral.experiments import capacity_sweep


def test_every_scenario_builds():
    for name in SCENARIOS:
        if not name.startswith("S7"):
            assert scenario_config(name).n_voters == 200
    assert scenario_config("S0_baseline").arrival_mode == "interarrival"
    assert scenario_config("S3_opening_rush").arrivals["dist"] == "gamma"
    with pytest.raises(ValueError):
        scenario_config("S9")


def test_overrides_apply_on_top_of_the_scenario():
    c = scenario_config("S0_baseline", {"n_voters": 50, "resources": {"booths": {"count": 4}}})
    assert c.n_voters == 50 and c.resources["booths"]["count"] == 4
    assert c.resources["urn"]["service"]["max"] == 10  # the scenario's urn is kept


def test_replications_report_mean_and_interval():
    out = run_replications(scenario_config("S1_flat_day", {"n_voters": 40}), reps=6, seed=1)
    m = out["metrics"]["time_in_station_all_mean_s"]
    assert m["n"] == 6 and m["ci95"][0] <= m["mean"] <= m["ci95"][1]
    assert out == run_replications(scenario_config("S1_flat_day", {"n_voters": 40}), reps=6, seed=1)
    with pytest.raises(ValueError):
        run_replications(scenario_config(), reps=1)


def test_capacity_sweep_more_staff_never_hurts_much():
    rows = capacity_sweep(
        scenario_config("S3_opening_rush", {"n_voters": 60}), [1, 4], [1, 2], reps=4, seed=2
    )
    t = {(r["verifiers"], r["booths"]): r["time_in_station_all_mean_s"]["mean"] for r in rows}
    assert t[(4, 2)] < t[(1, 1)]

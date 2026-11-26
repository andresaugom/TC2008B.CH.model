# TC2008B.CH.model

Mesa model of a single INE polling station. Consumed by the API repo (`TC2008B.CH.api`) as a git submodule.
See `PROJECT_CONTEXT.md` for the challenge context, decisions and open questions.

```
uv sync
uv run pytest
```

```python
from electoral import ElectionModel, metrics, scenario_config

m = ElectionModel(scenario_config("S3_opening_rush"), seed=1)  # same seed, same run
m.advance(3600)  # simulated seconds; m.step() = one tick; m.run_to_end()
m.events_since(0)
m.snapshot()
metrics(m)  # run metrics and, once finished, the election estimator
```

Time-stepped Mesa model, 1 tick = 1 simulated second, following `SIMULATION_SPEC.md` (in the API
repo). Replicated runs and scenario comparison:

```
uv run python -m electoral.experiments S3_opening_rush --reps 30
uv run python -m electoral.experiments S1_flat_day --sweep --reps 20   # S5 capacity sweep
```

`baseline.py` is the teacher's script, kept untouched as the reference for the statistical
regression test (`tests/test_baseline_regression.py`).

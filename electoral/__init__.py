from .config import Config
from .metrics import election_result, metrics
from .model import ElectionModel

__all__ = [
    "SCENARIOS",
    "Config",
    "ElectionModel",
    "election_result",
    "metrics",
    "run_replications",
    "scenario_config",
]


def __getattr__(name):
    # Lazy, so `python -m electoral.experiments` does not import its own module twice
    if name in ("SCENARIOS", "run_replications", "scenario_config"):
        from . import experiments

        return getattr(experiments, name)
    raise AttributeError(name)

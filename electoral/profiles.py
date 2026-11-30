"""Calibration profiles (specs/03 section 2): parameterization and validation targets of a casilla.

A profile is ``data/profiles/<id>.json``. Nothing here downloads data: a human builds the profile
with ``tools/build_profile.py`` from a PREP CSV placed in ``data/raw/``.
"""

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROFILE_DIR = DATA_DIR / "profiles"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,80}$")
CALIBRATED_ID = "calibrated"  # the profile S8_calibrated uses
REQUIRED = ("id", "source", "config", "validation_targets", "assumed")


def _dir(profile_dir) -> Path:
    return Path(profile_dir) if profile_dir else PROFILE_DIR


def load_profile(profile_id: str, profile_dir=None) -> dict:
    """Load and validate a profile; ValueError if unknown or malformed."""
    if not isinstance(profile_id, str) or not ID_RE.match(profile_id):
        raise ValueError("profile id must be letters, digits, '_' or '-'")
    path = _dir(profile_dir) / f"{profile_id}.json"
    if not path.is_file():
        raise ValueError(f"unknown profile {profile_id!r}")
    prof = json.loads(path.read_text())
    missing = [k for k in REQUIRED if k not in prof]
    if missing:
        raise ValueError(f"profile {profile_id!r} is missing {missing}")
    if prof["id"] != profile_id:
        raise ValueError(f"profile file {profile_id!r} declares id {prof['id']!r}")
    cfg = prof["config"]
    if not (isinstance(cfg.get("n_voters"), int) and cfg["n_voters"] >= 1):
        raise ValueError("profile config.n_voters must be an integer >= 1")
    t = prof["validation_targets"]
    if not isinstance(t, dict) or "vote_shares" not in t:
        raise ValueError("profile validation_targets needs vote_shares")
    return prof


def profile_config(profile_id: str, profile_dir=None) -> dict:
    """The config overrides of a profile (validated), with the profile id as provenance."""
    return {**load_profile(profile_id, profile_dir)["config"], "profile": profile_id}


def list_profiles(profile_dir=None) -> list[dict]:
    out = []
    for path in sorted(_dir(profile_dir).glob("*.json")):
        try:
            p = load_profile(path.stem, profile_dir)
        except (ValueError, json.JSONDecodeError):
            continue
        out.append(
            {
                "id": p["id"],
                "dataset": p["source"].get("dataset"),
                "n_voters": p["config"]["n_voters"],
                "synthetic": bool(p["source"].get("synthetic", False)),
            }
        )
    return out


def has_calibrated(profile_dir=None) -> bool:
    return (_dir(profile_dir) / f"{CALIBRATED_ID}.json").is_file()

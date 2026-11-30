"""Build a calibration profile from a PREP casilla-level CSV (specs/03 section 3).

    uv run python tools/build_profile.py --csv data/raw/prep.csv --state 14 --district 1 \
        --section 0123 --casilla B1 --election "PREP 2024 presidencia" --id my_profile

Nothing is downloaded here: a human places the CSV in ``data/raw/`` and confirms the column names
in ``data/prep_columns.json`` once (set ``confirmed_by_human`` to true).
"""

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ASSUMED = ["arrival profile", "service times", "p_senior..p_official"]


class ProfileError(Exception):
    pass


def load_columns(path: Path = HERE / "data" / "prep_columns.json") -> dict:
    return json.loads(Path(path).read_text())


def find_row(rows, columns: dict, state, district, section, casilla) -> dict:
    k = columns["key"]
    want = {
        k["state"]: state,
        k["district"]: district,
        k["section"]: section,
        k["casilla"]: casilla,
    }
    for row in rows:
        if all(str(row.get(col, "")).strip() == str(v).strip() for col, v in want.items()):
            return row
    raise ProfileError(f"no casilla matches {want}")


def _num(row, col, what):
    if col not in row:
        raise ProfileError(f"missing column {col!r} ({what}); fix data/prep_columns.json")
    try:
        return float(str(row[col]).replace(",", "").strip() or 0)
    except ValueError:
        raise ProfileError(f"column {col!r} ({what}) is not numeric: {row[col]!r}") from None


def build(rows, columns: dict, key: dict, election: str, profile_id: str, source_file="") -> dict:
    required = [
        columns["lista_nominal"],
        columns["total_votes"],
        columns["null_votes"],
        *columns["parties"].values(),
    ]
    header = set(rows[0]) if rows else set()
    missing = [c for c in required if c not in header]
    if missing:
        raise ProfileError(f"missing columns {missing}; confirm them in data/prep_columns.json")
    row = find_row(rows, columns, **key)
    lista = _num(row, columns["lista_nominal"], "lista nominal")
    total = _num(row, columns["total_votes"], "total votes")
    null = _num(row, columns["null_votes"], "null votes")
    votes = {p: _num(row, col, f"votes {p}") for p, col in columns["parties"].items()}
    valid = sum(votes.values())
    if total <= 0 or valid <= 0:
        raise ProfileError("the casilla has no votes")
    shares = {p: v / valid for p, v in votes.items()}
    p_null = null / total
    return {
        "id": profile_id,
        "source": {
            "dataset": election,
            "file": source_file,
            "downloaded": date.today().isoformat(),
            "row": {k: row[k] for k in list(row)[:12]},
        },
        "config": {
            "n_voters": int(total),
            "parties": list(shares),
            "vote_shares": shares,
            "p_null": p_null,
        },
        "validation_targets": {
            "turnout": total / lista if lista else None,
            "null_rate": p_null,
            "vote_shares": shares,
            "lista_nominal": int(lista),
        },
        "assumed": ASSUMED,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--district", required=True)
    p.add_argument("--section", required=True)
    p.add_argument("--casilla", required=True)
    p.add_argument("--election", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--columns", default=str(HERE / "data" / "prep_columns.json"))
    p.add_argument("--out", default=str(HERE / "data" / "profiles"))
    a = p.parse_args(argv)
    columns = load_columns(Path(a.columns))
    if not columns.get("confirmed_by_human"):
        print(
            "data/prep_columns.json is not marked confirmed_by_human: confirm the names first",
            file=sys.stderr,
        )
        return 2
    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    try:
        prof = build(
            rows,
            columns,
            dict(state=a.state, district=a.district, section=a.section, casilla=a.casilla),
            a.election,
            a.id,
            Path(a.csv).name,
        )
    except ProfileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = Path(a.out) / f"{a.id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prof, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

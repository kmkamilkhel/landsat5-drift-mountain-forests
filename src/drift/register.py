"""Results register: every number used in the paper, stored once with its source.

Updating a key replaces only that row; the replaced row is appended to ``results_register_history.csv``.
"""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

FIELDS = ["key", "value", "unit", "ci_low", "ci_high", "n", "method", "source_file", "notebook", "date"]


def _fmt(v):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def put(path: Path, key: str, value, unit="", ci_low=None, ci_high=None, n=None, method="", source_file="",
        notebook=""):  # fmt: skip
    """Add or replace one key in the register at ``path``."""
    path = Path(path)
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    new = {"key": key, "value": _fmt(value), "unit": unit, "ci_low": _fmt(ci_low), "ci_high": _fmt(ci_high),
           "n": _fmt(n), "method": method, "source_file": source_file, "notebook": notebook,
           "date": dt.date.today().isoformat()}  # fmt: skip
    old = [r for r in rows if r["key"] == key]
    if old:
        hist = path.with_name(path.stem + "_history.csv")
        write_header = not hist.exists()
        with hist.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
            if write_header:
                w.writeheader()
            w.writerows(old)
    rows = [r for r in rows if r["key"] != key] + [new]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

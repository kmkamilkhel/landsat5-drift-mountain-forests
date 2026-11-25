"""Share of the Landsat 5 orbit drift that a set of scenes captures (from scene times only).

The drift is a change of the local overpass time. For a set of usable scenes (one path/row or tile) the captured drift
is beta, the coefficient of year in: overpass time ~ 1 + year + 2 harmonics of the day of year, fitted over the scenes
of 1990-2011. A complete record has beta_ref, the slope of the reference overpass-time curve (one value per year,
equal weight). Availability A = beta / beta_ref: 1 for a complete record, below 1 where gaps remove drift years.
The expected sampled trend of F at a pixel is about (delta F / delta tau) x beta, so exposure = delta F x A up to a
constant.
"""

from __future__ import annotations

import numpy as np

from .geometry import season_removed_slope

YEARS = (1990, 2011)


def beta(years, overpass_hours) -> float:
    """Season-removed trend of the local overpass time (minutes per year) over a set of scenes."""
    years = np.asarray(years, dtype=float)
    keep = (years >= YEARS[0]) & (years < YEARS[1] + 1)
    if keep.sum() < 10:
        return np.nan
    return 60 * season_removed_slope(years[keep], np.asarray(overpass_hours, dtype=float)[keep])


def reference_curve(records: dict[str, tuple[np.ndarray, np.ndarray]], min_scenes=3) -> dict[int, float]:
    """Median over sets of the yearly median overpass-time anomaly (minutes; anomaly to each set's own median).

    ``records`` maps a set name to (decimal years, overpass hours). Years with < ``min_scenes`` scenes in a set do not
    count for that set.
    """
    per_year: dict[int, list[float]] = {}
    for years, hours in records.values():
        years, hours = np.asarray(years, dtype=float), np.asarray(hours, dtype=float)
        base = np.median(hours)
        y = np.floor(years).astype(int)
        for yr in np.unique(y):
            sel = y == yr
            if sel.sum() >= min_scenes and YEARS[0] <= yr <= YEARS[1]:
                per_year.setdefault(int(yr), []).append(60 * float(np.median(hours[sel]) - base))
    return {yr: float(np.median(v)) for yr, v in sorted(per_year.items())}


def beta_reference(curve: dict[int, float]) -> float:
    """OLS slope (minutes per year) of the reference curve, one value per year."""
    yr = np.array(list(curve), dtype=float)
    val = np.array(list(curve.values()))
    return float(np.polyfit(yr, val, 1)[0])

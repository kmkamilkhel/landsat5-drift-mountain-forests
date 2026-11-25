"""Per path/row parameters of the exposure map, from the Landsat 5 scene metadata only (no pixels).

For each WRS-2 path/row, from its usable scenes (Collection 2 Tier 1 L2, 1990-2011, CLOUD_COVER_LAND <= 70 %):
- usable-scene counts per period and per calendar month (month weights of the NIRv level);
- early (1995-1996) and late (2006-2007) median UTC overpass time; a period with < 3 scenes takes the other one minus
  or plus the median shift of the path/rows that have both (as at the tiles, applied globally);
- availability A = beta / beta_ref, beta_ref from the global yearly overpass-time curve;
- assessable: >= 3 of the 5 periods with >= 5 usable scenes;
- sun_both_sides: topocorr's rule on the usable scenes' sun azimuths.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from topocorr.stack import SUN_SIDE_SHARE, sun_sides

from . import availability

MAX_CLOUD_LAND = 70
PERIODS = {"1990-1994": (1990, 1994), "1995-1999": (1995, 1999), "2000-2002": (2000, 2002),
           "2003-2007": (2003, 2007), "2008-2011": (2008, 2011)}  # fmt: skip
EARLY, LATE = (1995, 1996), (2006, 2007)


def prepare(meta: pd.DataFrame) -> pd.DataFrame:
    """Add UTC hours, decimal year and month to the scene metadata."""
    meta = meta.copy()
    meta["utc_h"] = pd.to_timedelta(meta["SCENE_CENTER_TIME"].astype(str).str.slice(0, 8)).dt.total_seconds() / 3600
    date = pd.to_datetime(meta["DATE_ACQUIRED"])
    meta["month"] = date.dt.month
    meta["year"] = date.dt.year + (date.dt.day_of_year - 1) / 365.25 + meta["utc_h"] / 24 / 365.25
    return meta


def unwrap_utc(meta: pd.DataFrame) -> pd.DataFrame:
    """Put each path/row's UTC hours within 12 h of their circular mean.

    Near 140-150 E the overpass is close to midnight UTC (early about 23.6 h, late about 0.3 h): without this, medians
    and the overpass-time trend mix 23.x and 0.x hours. Unwrapped hours can lie below 0 or above 24; the sun position
    uses the hour angle, which repeats every 24 h, so the Earth Engine maths is unchanged.
    """
    meta = meta.copy()
    ang = meta["utc_h"] / 24 * 2 * np.pi
    key = [meta["WRS_PATH"], meta["WRS_ROW"]]
    s = np.sin(ang).groupby(key).transform("mean")
    c = np.cos(ang).groupby(key).transform("mean")
    centre = (np.arctan2(s, c) / (2 * np.pi) * 24) % 24
    meta["utc_h"] = centre + ((meta["utc_h"] - centre + 12) % 24) - 12
    return meta


def table(meta: pd.DataFrame, max_cloud: float = MAX_CLOUD_LAND, beta_ref: float | None = None,
          default_shift_min: float = 43.5, min_both: int = 20, centroids: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per path/row with the parameters listed in the module docstring."""
    meta = unwrap_utc(prepare(meta))
    usable = meta[meta["CLOUD_COVER_LAND"].between(0, max_cloud)]
    if beta_ref is None:
        recs = {k: (g["year"].values, g["utc_h"].values) for k, g in usable.groupby(["WRS_PATH", "WRS_ROW"])}
        beta_ref = availability.beta_reference(availability.reference_curve(recs))
    rows = []
    for (path, row), g in meta.groupby(["WRS_PATH", "WRS_ROW"]):
        u = usable[(usable["WRS_PATH"] == path) & (usable["WRS_ROW"] == row)]
        yr = np.floor(u["year"]).astype(int)
        rec = {"path": int(path), "row": int(row), "n_all": len(g), "n_usable": len(u)}
        rec.update({f"n_{p}": int(((yr >= a) & (yr <= b)).sum()) for p, (a, b) in PERIODS.items()})
        rec.update({f"w_m{m:02d}": int((u["month"] == m).sum()) for m in range(1, 13)})
        for name, (a, b) in (("early", EARLY), ("late", LATE)):
            sel = (yr >= a) & (yr <= b)
            rec[f"{name}_utc_h"] = float(u["utc_h"][sel].median()) if sel.sum() >= 3 else np.nan
        b_ = availability.beta(u["year"].values, u["utc_h"].values)
        rec["beta_min_per_yr"] = b_
        rec["availability"] = b_ / beta_ref
        north, south = sun_sides(u["SUN_AZIMUTH"].values) if len(u) else (0, 0)
        total = north + south
        rec["sun_both_sides"] = int(total > 0 and min(north, south) >= SUN_SIDE_SHARE * total)
        rows.append(rec)
    t = pd.DataFrame(rows)
    if centroids is not None:  # WRS-2 polygon centroids (notebook 06), columns PATH, ROW, lon, lat
        c = centroids.rename(columns={"PATH": "path", "ROW": "row"})[["path", "row", "lon", "lat"]]
        t = t.merge(c, on=["path", "row"], how="left")
    both = t.dropna(subset=["early_utc_h", "late_utc_h"])
    # fewer than ``min_both`` path/rows with both periods (small regions): the nine-tile shift (notebook 01)
    shift = float(np.median(both["late_utc_h"] - both["early_utc_h"])) if len(both) >= min_both else default_shift_min / 60
    t["fallback"] = ""
    late_missing = t["late_utc_h"].isna() & t["early_utc_h"].notna()
    early_missing = t["early_utc_h"].isna() & t["late_utc_h"].notna()
    t.loc[late_missing, "late_utc_h"] = t.loc[late_missing, "early_utc_h"] + shift
    t.loc[late_missing, "fallback"] = "late from shift"
    t.loc[early_missing, "early_utc_h"] = t.loc[early_missing, "late_utc_h"] - shift
    t.loc[early_missing, "fallback"] = "early from shift"
    periods_ok = (t[[f"n_{p}" for p in PERIODS]] >= 5).sum(axis=1) >= 3
    t["assessable"] = (periods_ok & t["early_utc_h"].notna() & t["availability"].notna()).astype(int)
    t.loc[t["assessable"] == 0, "availability"] = 0.0  # no exposure from non-assessable path/rows
    t.attrs.update(shift_min=60 * shift, beta_ref=beta_ref, n_both=len(both))
    return t

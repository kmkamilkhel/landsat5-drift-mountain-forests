"""Audit of published Landsat aspect and trend results: the drift artefact the illumination model predicts for
each study's index, cover, latitude, years, sensors and season. Uses the geometry and NDVI machinery of xie.py
(unchanged) and the tile stack models; no Earth Engine.

Per curve (one tile and stratum, all bands from that curve) the annual index on ideal slopes is computed from flat
band levels times F_b = (cos i + c_b) / (cos z + c_b); the artefact is the OLS trend of the class-mean index minus the
flat index. Curves qualify for a run set only if every band used is fitted over all zeniths of the runs and c >= 0
there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from topocorr import _reference as ref

from . import geometry as G
from . import points as P
from . import xie as X

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
# Crist (1985) TM reflectance-factor tasselled cap, as tabulated by Kingfield et al. (2017), bands TM 1-5 and 7.
TC_BRIGHTNESS = np.array([0.2043, 0.4158, 0.5524, 0.5741, 0.3124, 0.2303])
TC_GREENNESS = np.array([-0.1603, -0.2819, -0.4934, 0.7940, -0.0002, -0.1446])
INDEX_BANDS = {"ndvi": ("red", "nir"), "kndvi": ("red", "nir"), "evi": ("blue", "red", "nir"), "evi2": ("red", "nir"),
               "tca": BANDS}  # fmt: skip
OPERATING = {"L5": (1984, 2011), "L7": (1999, 2023), "L8": (2013, 2100), "L9": (2022, 2100)}


# ---- indices ---------------------------------------------------------------------------------------------------


def index(name: str, b: dict) -> np.ndarray:
    """Vegetation index from band arrays (surface reflectance); broadcasts."""
    red, nir = b["red"], b["nir"]
    if name == "ndvi":
        return (nir - red) / (nir + red)
    if name == "kndvi":  # sigma = 0.5 (NIR + red), Bayle et al. (2025)
        sigma = 0.5 * (nir + red)
        return np.tanh(((nir - red) / (2 * sigma)) ** 2)
    if name == "evi":
        return 2.5 * (nir - red) / (nir + 6 * red - 7.5 * b["blue"] + 1)
    if name == "evi2":
        return 2.5 * (nir - red) / (nir + 2.4 * red + 1)
    if name == "tca":  # degrees
        stack = np.stack([b[k] for k in BANDS], axis=-1)
        return np.degrees(np.arctan2(stack @ TC_GREENNESS, stack @ TC_BRIGHTNESS))
    raise ValueError(name)


def ndvi_levels(ndvi: float, nir: float = 0.30) -> dict:
    """Flat band levels with a given NDVI (NDVI and kNDVI depend only on the NDVI)."""
    return {"nir": nir, "red": nir * (1 - ndvi) / (1 + ndvi)}


def flat_levels(tp: Path, tile: str, cover: str, max_slope: float = 10.0) -> tuple[dict, int]:
    """Median of usable June-August Landsat 5 observations of the cover's points with slope < max_slope."""
    d = P.load(tp, tile)
    pts = d["pts"]
    codes = pts["stratum"].astype(int)
    sel = (P.stable_forest(pts) if cover == "forest" else (codes // 10 == 30)) & (pts["slope"] < max_slope)
    month = pd.to_datetime(d["time_ms"], unit="ms").month.values
    imgs = (d["sensor"] == "L5") & np.isin(month, (6, 7, 8))
    use = d["usable"][imgs][:, sel]
    out = {b: float(np.nanmedian(np.where(use, d["data"][b][imgs][:, sel], np.nan))) for b in BANDS}
    return out, int(sel.sum())


# ---- overpass times --------------------------------------------------------------------------------------------


def l5_times(pl: pd.DataFrame, lat: float, years) -> pd.Series:
    """Landsat 5 local solar time per year (xie.l5_band_times for 1990-2011; 1984-1989 = the 1990-1994 median)."""
    t = X.l5_band_times(pl, lat, range(1990, 2012)).set_index("year")["lst_h"]
    early = float(t.loc[1990:1994].median())
    return pd.Series({y: (float(t[y]) if y >= 1990 else early) for y in years if y <= 2011})


def tile_offsets(tp: Path, tile: str, lon: float) -> dict:
    """Landsat 7 (1999-2012) and Landsat 8 (2013-2020) minus late Landsat 5 (2006-2011), hours, June-September."""
    imgs = []
    for f in ("lookup_tm.json", "lookup_oli.json"):
        imgs += json.loads((tp / tile / f).read_text(encoding="utf-8"))["images"]
    tt = X.tile_times(imgs, lon)
    late = tt[(tt.sensor == "L5") & tt.year.between(2006, 2011)].lst_h.median()
    return {"L7": float(tt[(tt.sensor == "L7") & tt.year.between(1999, 2012)].lst_h.median() - late),
            "L8": float(tt[(tt.sensor == "L8") & tt.year.between(2013, 2020)].lst_h.median() - late)}  # fmt: skip


def sensor_time(sensor: str, year: int, l5: pd.Series, offs: dict, post_shift_min: float = 0.0,
                pre_shift_min: float = 0.0) -> float:  # fmt: skip
    """Local solar time (h): Landsat 5 from the band series (pre-1990 years shifted by pre_shift_min); Landsat 7 and
    8/9 = late Landsat 5 + the tile offset (Landsat 7 after 2017: adopted offset, held after 2020); +post_shift_min on
    Landsat 7 and 8/9 after 2012."""
    if sensor == "L5":
        return float(l5[year]) + (pre_shift_min / 60 if year < 1990 else 0.0)
    late = float(l5.loc[2006:2011].median())
    extra = post_shift_min / 60 if year >= 2013 else 0.0
    if sensor == "L7":
        return late + offs["L7"] + X.l7_mlt_change_h(min(year, 2020)) + extra
    return late + offs["L8"] + extra


def operating(sensors, year: int) -> list[str]:
    return [s for s in sensors if OPERATING[s][0] <= year <= OPERATING[s][1]]


# ---- curves ----------------------------------------------------------------------------------------------------


def curve_candidates(models: dict, cover: str, slope: float) -> list[tuple[str, int]]:
    """(tile, stratum code) pairs for a cover and slope (grass 301/302; forest density classes 10-13, slope class)."""
    cls = 1 if slope <= 25 else 2
    codes = [301 if slope <= 25 else 302] if cover == "grass" else [d * 10 + cls for d in (10, 11, 12, 13)]
    return [(t, c) for t, m in models.items() for c in codes if c in m.codes]


def qualifies(model, code: int, bands, zeniths: np.ndarray) -> bool:
    """Every band fitted over all zeniths (zmin <= min, zmax >= max) and c >= 0 there."""
    for b in bands:
        cur = model.curve(b, code)
        if cur is None or cur.zmin > zeniths.min() or cur.zmax < zeniths.max():
            return False
        if np.any(np.asarray(model.c(b, code, zeniths), float) < 0):
            return False
    return True


def run_artefact(runs: list, aspects: dict, slope: float, levels: dict, idx: str, model, code: int,
                 date_mode: str = "single") -> dict:  # fmt: skip
    """Annual class-mean index artefact (index on the slope minus flat index) per aspect class.

    runs: list of (year, [(zenith, azimuth), ...]) with all candidate overpasses of a year (sensors x dates); they are
    averaged with equal weight (pooled sensors; for chipman also the dates of the summer mean).
    """
    bands = INDEX_BANDS[idx]
    flat = index(idx, {b: np.asarray(levels[b]) for b in bands})
    out = {name: [] for name in aspects}
    for _, cand in runs:
        z = np.array([c[0] for c in cand])
        a = np.array([c[1] for c in cand])
        cvals = {b: np.asarray(model.c(b, code, z), float) for b in bands}
        for name, asp in aspects.items():
            ci = G.cos_incidence(z[:, None], a[:, None], slope, asp[None, :])
            bb = {b: levels[b] * ref.illumination_factor(ci, z[:, None], cvals[b][:, None]) for b in bands}
            out[name].append(float(index(idx, bb).mean(axis=0).mean() - flat))
    return {k: np.array(v) for k, v in out.items()}


def trend_per_decade(years, values) -> float:
    return X.ols_per_year(years, values) * 10

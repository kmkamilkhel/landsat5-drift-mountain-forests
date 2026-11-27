"""Viability check for re-testing Xie et al. (2025): expected NDVI artefact of the overpass-time changes on ideal
grassland slopes of the Tibetan Plateau. Geometry and the illumination factor only; no Earth Engine.

The NDVI of a slope is computed from the flat-ground NDVI and the illumination factors of Eq. (1),
F_b = (cos i + c_b) / (cos z + c_b) (topocorr's illumination_factor, as in synth.response):

    NDVI_slope = (N F_N - R F_R) / (N F_N + R F_R) = (F_N - k F_R) / (F_N + k F_R),  k = R / N = (1 - NDVI) / (1 + NDVI)

so the artefact depends on the flat NDVI only, not on the absolute red and NIR reflectance.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from topocorr import _reference as ref

from . import geometry as G

WEST, EAST = (225, 315), (45, 135)  # Xie et al. (2025) and this project: aspect classes, degrees
XIE_DIFF_PER_DECADE = 5.0e-3  # (0.0040 - 0.0035) NDVI per year x 10
XIE_GAI_PER_YEAR = 0.00067
L7_NOMINAL_MLT_H = 10 + 5 / 60  # middle of the 10:00 +/- 15 min requirement band (assumption)
L7_MAX = (dt.datetime(2017, 8, 12), 10 + 14 / 60 + 18 / 3600)  # Qiu et al. (2021), measured maximum
L7_END = (dt.datetime(2020, 12, 31), 9 + 15 / 60)  # USGS Landsat 7 maneuvers page: forecast, not a measurement


# ---- overpass times ------------------------------------------------------------------------------------------


def inventory_plateau(inv: pd.DataFrame, centroids: pd.DataFrame, lon_range=(78.0, 102.0), lat_range=(25.0, 41.0),
                      max_cloud: float = 70.0) -> pd.DataFrame:  # fmt: skip
    """Landsat 5 scenes of the plateau path/rows with local solar time (UTC + centroid longitude / 15)."""
    pr = inv["scene_id"].str.slice(5, 11)
    inv = inv.assign(path=pr.str.slice(0, 3).astype(int), row=pr.str.slice(3, 6).astype(int))
    c = centroids.rename(columns={"PATH": "path", "ROW": "row"})
    c = c[c["lon"].between(*lon_range) & c["lat"].between(*lat_range)]
    out = inv.merge(c[["path", "row", "lon", "lat"]], on=["path", "row"], how="inner")
    out = out[out["cloud_cover_land"].between(0, max_cloud)].copy()
    date = pd.to_datetime(out["date"])
    utc_h = pd.to_timedelta(out["scene_centre_time_utc"].astype(str).str.slice(0, 8)).dt.total_seconds() / 3600
    out["year"], out["month"] = date.dt.year, date.dt.month
    out["lst_h"] = (utc_h + out["lon"] / 15) % 24
    out["utc"] = date + pd.to_timedelta(utc_h, unit="h")
    return out


def l5_band_times(pl: pd.DataFrame, lat: float, years, half: float = 2.5, min_scenes: int = 3) -> pd.DataFrame:
    """Median Landsat 5 local solar time per year in the latitude band lat +/- half: July-August scenes; a year with
    fewer than ``min_scenes`` uses June-September; years still missing are interpolated linearly."""
    band = pl[pl["lat"].between(lat - half, lat + half)]
    rows = []
    for y in years:
        g = band[(band["year"] == y) & band["month"].isin((7, 8))]
        source = "Jul-Aug"
        if len(g) < min_scenes:
            g = band[(band["year"] == y) & band["month"].isin((6, 7, 8, 9))]
            source = "Jun-Sep"
        rows.append({"year": y, "lst_h": float(g["lst_h"].median()) if len(g) >= min_scenes else np.nan,
                     "n": len(g), "source": source if len(g) >= min_scenes else "interpolated"})  # fmt: skip
    t = pd.DataFrame(rows)
    t["lst_h"] = t["lst_h"].interpolate(limit_direction="both")
    return t


def tile_times(lookup_images: list, lon: float, months=(6, 7, 8, 9)) -> pd.DataFrame:
    """Local solar time of the tile's scenes (all sensors) in the given months."""
    t = pd.DataFrame([{"sensor": im["sensor"], "time": im["time"]} for im in lookup_images])
    utc = pd.to_datetime(t["time"], unit="ms")
    t["year"], t["month"] = utc.dt.year, utc.dt.month
    t["lst_h"] = (utc.dt.hour + utc.dt.minute / 60 + utc.dt.second / 3600 + lon / 15) % 24
    return t[t["month"].isin(months)]


L7_DRIFT_MIN = -45.0  # USGS: from the 10:00 mean local time to 9:15 by 2020 (equatorial crossing; forecast)


def l7_mlt_change_h(year: int) -> float:
    """Offset (hours) added to the measured Landsat 7 local solar time after the drift began: 0 up to 2017,
    then linear to -45 min in 2020 (the USGS 10:00 to 9:15 change of the equatorial mean local time, applied as an
    offset to the local times measured at the tiles); 2021 onwards held at -45 min."""
    if year <= 2017:
        return 0.0
    return L7_DRIFT_MIN / 60 * min(year - 2017, 3) / 3


def l7_mlt_change_h_d136(year: int) -> float:
    """The earlier variant, kept for comparison: change from a nominal 10:05, linear from the measured maximum
    10:14:18 on 12 Aug 2017 (Qiu et al. 2021) to 9:15 at the end of 2020, on 15 July of each year."""
    if year < 2017:
        return 0.0
    t = dt.datetime(year, 7, 15)
    (t0, m0), (t1, m1) = L7_MAX, L7_END
    if t <= t0:
        return m0 - L7_NOMINAL_MLT_H
    f = (t - t0).total_seconds() / (t1 - t0).total_seconds()
    return m0 + f * (m1 - m0) - L7_NOMINAL_MLT_H


# ---- illumination and NDVI -----------------------------------------------------------------------------------


def sun(lat: float, lon: float, year: int, month: int, day: int, lst_h: float) -> tuple[float, float]:
    """Solar zenith and azimuth (degrees) at a local mean solar time on a date (geometry.sun_position)."""
    doy = dt.date(year, month, day).timetuple().tm_yday
    z, a = G.sun_position(lat, lon, np.array([G.utc_at(year, doy, lon, lst_h)]))
    return float(z[0]), float(a[0])


def class_aspects(cls: tuple[int, int]) -> np.ndarray:
    """Aspects of a class at 1-degree steps, upper bound excluded (aspect >= lo and < hi)."""
    return np.arange(cls[0], cls[1], 1.0)


def ndvi_slope(ndvi_flat, ci, zen, c_red, c_nir):
    """NDVI of a slope with flat-ground NDVI ``ndvi_flat`` under Eq. (1); broadcasts."""
    k = (1 - ndvi_flat) / (1 + ndvi_flat)
    f_red = ref.illumination_factor(ci, zen, c_red)
    f_nir = ref.illumination_factor(ci, zen, c_nir)
    return (f_nir - k * f_red) / (f_nir + k * f_red)


def ols_per_year(years, values) -> float:
    """OLS slope of values on year (per year); NaN values dropped."""
    y, v = np.asarray(years, float), np.asarray(values, float)
    ok = np.isfinite(v)
    return float(np.polyfit(y[ok], v[ok], 1)[0])


# ---- forest cross-check (notebook 35, section 4) ---------------------------------------------------------------


def theil_sen_deseasonalised(years, values, harmonics: int = 2) -> float:
    """Theil-Sen slope (per year) of the series after removing ``harmonics`` of the day of year (as diagnose)."""
    return ref.theil_sen(years, ref.deseasonalise(years, values, harmonics))


def forest_point_trends(d: dict, model, images: np.ndarray, west: np.ndarray, east: np.ndarray, *, c_mode: str = "own",
                        slope_mode: str = "own", ndvi_mode: str = "own", harmonics: int = 2, min_obs: int = 20,
                        with_diagnose: bool = False) -> dict:  # fmt: skip
    """Per-point NDVI drift trend (per year) of the W and E points from F x one flat level (the quantity of
    topocorr's diagnose_pixel), on the usable observations within ``images``.

    c_mode "own" (the point's stratum curve) or "median" (median of the tile's forest strata curves);
    slope_mode "own" or "median" (median slope of the W and E points, own aspect); ndvi_mode "own" (the median ratio
    of the point's observations to F per band) or "tile" (the tile-median NDVI of the W and E points). Points with a
    negative c on a used image are skipped, as in drift_correction.py. With ``with_diagnose`` the result also holds
    topocorr's own drift_trend for the "own" settings.
    """
    from . import points as P

    pts, zen, azi, yrs = d["pts"], d["zen"], d["azi"], d["years"]
    codes = pts["stratum"].astype(int)
    we = west | east
    cc = {}

    def c_of(code):
        if code not in cc:
            cc[code] = {b: np.array([model.c(b, code, z) for z in zen], float) for b in ("red", "nir")}
        return cc[code]

    fcodes = sorted({int(c) for c in codes[P.stable_forest(pts)] if int(c) in model.codes})
    cmed = {b: np.nanmedian([c_of(c)[b] for c in fcodes], axis=0) for b in ("red", "nir")}
    slope_med = float(np.median(pts["slope"][we]))
    with np.errstate(all="ignore"):
        nd = (d["data"]["nir"] - d["data"]["red"]) / (d["data"]["nir"] + d["data"]["red"])
    nd_tile = float(np.nanmedian(np.where(d["usable"][images][:, we], nd[images][:, we], np.nan)))
    out = {"W": [], "E": [], "W_diag": [], "E_diag": []}
    for side, sel in (("W", west), ("E", east)):
        for k in np.flatnonzero(sel):
            own = c_of(int(codes[k]))
            red, nir = d["data"]["red"][:, k], d["data"]["nir"][:, k]
            use = d["usable"][:, k] & images & (red > 0) & (nir > 0)
            if use.sum() < min_obs or not all(np.all(own[b][use] >= 0) for b in own):
                continue
            c = own if c_mode == "own" else cmed
            slope = pts["slope"][k] if slope_mode == "own" else slope_med
            ci = G.cos_incidence(zen, azi, slope, pts["aspect"][k])
            F = {b: ref.illumination_factor(ci, zen, c[b]) for b in c}
            if ndvi_mode == "own":
                flat = {b: np.median((d["data"][b][:, k] / F[b])[use]) for b in c}
                pred = (flat["nir"] * F["nir"] - flat["red"] * F["red"]) / (flat["nir"] * F["nir"] + flat["red"] * F["red"])
            else:
                pred = ndvi_slope(nd_tile, ci, zen, c["red"], c["nir"])
            out[side].append(theil_sen_deseasonalised(yrs[use], pred[use], harmonics))
            if with_diagnose:
                ci_true = G.cos_incidence(zen, azi, pts["slope"][k], pts["aspect"][k])
                r = ref.diagnose_pixel(yrs, {"red": red, "nir": nir}, ci_true, zen, own, index_name="ndvi", usable=use)
                out[f"{side}_diag"].append(r["drift_trend"])
    return {k: np.array(v) for k, v in out.items()}


def w_minus_e_medians(t: dict, suffix: str = "") -> float:
    """W - E of the median point trends, 1e-3 per decade."""
    return float((np.median(t["W" + suffix]) - np.median(t["E" + suffix])) * 1e4)

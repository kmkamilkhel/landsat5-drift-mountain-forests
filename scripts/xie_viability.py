"""Plain-script copy of notebooks/35_xie_viability.ipynb (same code, same outputs; generated from the notebook's
cells). Run from the project root: conda run -n drift-paper python scripts/xie_viability.py"""

from IPython.display import display  # noqa: E402

# # 35 Xie et al. (2025): viability of a re-test (local, no Earth Engine)
#
# Plan and thresholds fixed before any number. Question: could the overpass-time changes of
# a Landsat 5/7/8 record produce a west-minus-east (W - E) NDVI trend difference on Tibetan Plateau grassland slopes
# that is a meaningful share of what Xie et al. (2025, GRL) report (0.0040 vs 0.0035 NDVI per year, 1991-2020,
# July-August maximum NDVI)?
#
# Model: NDVI on an ideal slope from the flat-ground NDVI and the illumination factor of Eq. (1),
# F_b = (cos i + c_b) / (cos z + c_b), with the sun at each year's overpass time; trend = OLS of the annual
# artefact (NDVI on the slope minus flat NDVI) on year. Order: input checks, overpass times, c curves, the forest
# cross-check (section 4; the check fixed in the plan failed and is kept, with the diagnosis that followed), then
# grassland. Units: 1e-3 NDVI per decade unless stated. A plain-script copy, `scripts/xie_viability.py`, writes the same
# outputs. Run time: a few minutes.

import json
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import topocorr
from tqdm.auto import tqdm

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from drift import geometry as G  # noqa: E402
from drift import points as P  # noqa: E402
from drift import register  # noqa: E402
from drift import xie as X  # noqa: E402

TP = ROOT / "Datasets" / "03_analysis_ready" / "tile_points"
OUT = ROOT / "analyses" / "method-paper" / "tables" / "xie_viability"
OUT.mkdir(parents=True, exist_ok=True)
REGISTER = ROOT / "logs" / "results_register.csv"
NOTEBOOK = "notebooks/35_xie_viability.ipynb"
TILES = P.MID_LATITUDE_TESTABLE
LON = 90.0  # longitude used to place local solar times on the UTC axis (sun position depends on local time)
YEARS = np.arange(1991, 2021)
DATES = {"1 Jul": (7, 1), "1 Aug": (8, 1), "31 Aug": (8, 31)}
LATS, SLOPES, NDVIS = (28.0, 33.0, 38.0), (5.0, 10.0, 15.0, 20.0, 25.0), (0.2, 0.4, 0.6)
CENTRAL = {"lat": 33.0, "slope": 15.0, "ndvi": 0.4, "date": "1 Aug", "aspect": "class", "mix": "mean", "shift": 0}


def put(key, value, unit="", method="", source_file="", n=None, lo=None, hi=None):
    register.put(REGISTER, f"xie_viab_{key}", value, unit=unit, ci_low=lo, ci_high=hi, n=n, method=method,
                 source_file=source_file, notebook=NOTEBOOK)

# ## 1 Xie et al. (2025): methods as read in the main text
#
# The Supporting Information is not in the folder; entries it would settle are marked "not stated in the main text".

xie = pd.DataFrame([
    ("Sensors", "Landsat 5 TM, 7 ETM+, 8 OLI surface reflectance, processed in Google Earth Engine"),
    ("Years", "1991-2020 (GAI before 1991 limited, about 50 % availability)"),
    ("Sensor mix per year", "not stated in the main text (July-August maximum over the available images)"),
    ("SLC-off Landsat 7 use", "not stated in the main text"),
    ("Cloud masking", "CFMask"),
    ("Harmonisation", "Roy et al. (2016) spectral harmonisation to standardise NDVI (OLI to ETM+)"),
    ("Compositing", "per pixel, maximum NDVI of July and August, each year"),
    ("DEM", "ASTER GDEM v2, 30 m; Eq. (1) prints Aspect = atan2(dZ/dY, -dZ/dX) without the compass conversion; "
             "assumed here to be the usual compass aspect"),
    ("Slope range", "5-25 deg (steeper pixels excluded to limit topographic effects)"),
    ("West / east", "aspect 225-315 deg / 45-135 deg"),
    ("Land cover", "ESA WorldCover grassland, resampled to 30 m"),
    ("Averaging", "NDVI averaged over west and east pixels within 3 x 3 km cells (cells with < 50 pixels masked)"),
    ("Asymmetry index", "GAI = NDVI_west / NDVI_east per cell; trend of plateau-mean GAI +0.00067 per year"),
    ("NDVI trends", "0.0040 (west) and 0.0035 (east) NDVI per year; estimator and averaging of the two series "
                    "not stated in the main text (Fig. 3 for GAI: linear regression)"),
    ("Extent", "Tibetan Plateau grassland; coordinates not given in the text (plateau about 26-40 N, 73-104 E)"),
], columns=["item", "Xie et al. (2025)"])
xie.to_csv(OUT / "xie2025_methods.csv", index=False)
with pd.option_context("display.max_colwidth", 200):
    display(xie)

# ## 2 Input checks and overpass times
#
# Landsat 5: the local scene inventory (Collection 2 Tier 1 L2, 1990-2011), plateau path/rows by WRS-2 centroid
# (78-102 E, 25-41 N), local solar time = UTC + centroid longitude / 15. First a check of `geometry.sun_position`
# against the inventory's own sun angles.

inv = pd.read_csv(ROOT / "analyses" / "method-paper" / "tables" / "scene_inventory" / "landsat5_scene_inventory.csv.gz")
cen = pd.read_csv(ROOT / "Datasets" / "02_processed" / "wrs2" / "wrs2_centroids.csv")
pl = X.inventory_plateau(inv, cen)
print(f"plateau Landsat 5 scenes (cloud <= 70 %): {len(pl):,}, path/rows: {pl.groupby(['path', 'row']).ngroups}")

chk = pl[pl["month"].isin((7, 8))].sample(300, random_state=0)
zz, aa = G.sun_position(chk["lat"].values, chk["lon"].values, chk["utc"].values.astype("datetime64[ms]"))
dz = zz - chk["sun_zenith_deg"].values
da = (aa - chk["sun_azimuth_deg"].values % 360 + 180) % 360 - 180
sun_check = pd.Series({"zenith median abs diff": np.median(np.abs(dz)), "zenith max abs diff": np.max(np.abs(dz)),
                       "azimuth median abs diff": np.median(np.abs(da)), "azimuth max abs diff": np.max(np.abs(da))})
display(sun_check.round(3).to_frame("deg"))
put("sun_check_zenith_max_absdiff", float(sun_check["zenith max abs diff"]), "deg",
    "geometry.sun_position at the WRS-2 centroid vs the inventory's scene sun zenith, 300 plateau July-August scenes",
    "analyses/method-paper/tables/scene_inventory/landsat5_scene_inventory.csv.gz", n=300)

l5 = {lat: X.l5_band_times(pl, lat, range(1990, 2012)) for lat in LATS}
l5_tab = pd.concat({f"{lat:.0f} N": t.set_index("year") for lat, t in l5.items()}, axis=1)
l5_tab.to_csv(OUT / "landsat5_local_time_by_band.csv")
summary = []
for lat, t in l5.items():
    early = t[t.year.between(1991, 1996)].lst_h.median()
    late = t[t.year.between(2006, 2011)].lst_h.median()
    summary.append({"lat": lat, "early 1991-1996 (h)": early, "late 2006-2011 (h)": late,
                    "shift (min)": (late - early) * 60, "interpolated years": int((t.source == "interpolated").sum()),
                    "Jun-Sep years": int((t.source == "Jun-Sep").sum())})
summary = pd.DataFrame(summary).set_index("lat")
display(summary.round(3))
for lat in LATS:
    put(f"l5_early_lst_{lat:.0f}n", summary.loc[lat, "early 1991-1996 (h)"], "h local solar time",
        "median Landsat 5 July-August local solar time, plateau path/rows, band +/- 2.5 deg, 1991-1996",
        "analyses/method-paper/tables/xie_viability/landsat5_local_time_by_band.csv")
    put(f"l5_late_lst_{lat:.0f}n", summary.loc[lat, "late 2006-2011 (h)"], "h local solar time",
        "as l5_early but 2006-2011", "analyses/method-paper/tables/xie_viability/landsat5_local_time_by_band.csv")

# Landsat 7 and 8: offsets from late Landsat 5 (2006-2011) at Kalam and Ghandruk (June-September scenes;
# Landsat 7 1999-2012, Landsat 8 2013-2020), mean of the two tiles. Check of the latitude transfer: Landsat 5 at each
# tile against the plateau band centred on the tile's latitude. Landsat 7 after 2017: the
# USGS change of the equatorial mean local time (10:00 to 9:15 by 2020, a forecast) applied as an offset to the measured
# Landsat 7 local times, linear from 0 in 2017 to -45 min in 2020 (`xie.l7_mlt_change_h`); the earlier variant (from the
# 10:14:18 maximum of Qiu et al. 2021) is kept as a sensitivity, with +/- 10 min on all Landsat 7 and 8 times after 2012.

TILE_LON = {"kalam": 72.58, "ghandruk": 83.82}
TILE_LAT = {"kalam": 35.49, "ghandruk": 28.40}
off_rows = []
for tile, lon in TILE_LON.items():
    imgs = []
    for f in ("lookup_tm.json", "lookup_oli.json"):
        imgs += json.loads((TP / tile / f).read_text(encoding="utf-8"))["images"]
    tt = X.tile_times(imgs, lon)
    l5late = tt[(tt.sensor == "L5") & tt.year.between(2006, 2011)].lst_h.median()
    l7 = tt[(tt.sensor == "L7") & tt.year.between(1999, 2012)].lst_h.median()
    l8 = tt[(tt.sensor == "L8") & tt.year.between(2013, 2020)].lst_h.median()
    band = X.l5_band_times(pl, TILE_LAT[tile], range(2006, 2012))
    off_rows.append({"tile": tile, "L5 late (h)": l5late, "L7 (h)": l7, "L8 2013-2020 (h)": l8,
                     "L7 - L5 late (min)": (l7 - l5late) * 60, "L8 - L5 late (min)": (l8 - l5late) * 60,
                     "plateau band L5 late (h)": band.lst_h.median(),
                     "tile - plateau band (min)": (l5late - band.lst_h.median()) * 60})
offs = pd.DataFrame(off_rows).set_index("tile")
display(offs.round(3))
OFF_L7 = offs["L7 - L5 late (min)"].mean() / 60
OFF_L8 = offs["L8 - L5 late (min)"].mean() / 60
l7_change = pd.DataFrame({"adopted offset (min)": {y: X.l7_mlt_change_h(y) * 60 for y in range(2013, 2021)},
                          "earlier variant (min)": {y: X.l7_mlt_change_h_d136(y) * 60 for y in range(2013, 2021)}})
display(l7_change.round(1).T)
L7_CHANGE = {"adopted": X.l7_mlt_change_h, "earlier": X.l7_mlt_change_h_d136}
L7_VARIANT = "adopted"
offs.to_csv(OUT / "sensor_offsets_tiles.csv")
put("offset_l7_min", OFF_L7 * 60, "min", "Landsat 7 (1999-2012) minus late Landsat 5 (2006-2011) local solar time, "
    "June-September, mean of Kalam and Ghandruk", "analyses/method-paper/tables/xie_viability/sensor_offsets_tiles.csv")
put("offset_l8_min", OFF_L8 * 60, "min", "Landsat 8 (2013-2020) minus late Landsat 5 local solar time, as offset_l7",
    "analyses/method-paper/tables/xie_viability/sensor_offsets_tiles.csv")


def sensor_time(sensor, year, lat, shift_min=0.0, l7_variant=None):
    """Local solar time (h) of a sensor in a year at a latitude; shift applies after 2012 (L7 and L8)."""
    late = l5[lat][l5[lat].year.between(2006, 2011)].lst_h.median()
    extra = shift_min / 60 if year >= 2013 else 0.0
    if sensor == "L5":
        return float(l5[lat].set_index("year").lst_h[year])
    if sensor == "L7":
        return late + OFF_L7 + L7_CHANGE[l7_variant or L7_VARIANT](year) + extra
    return late + OFF_L8 + extra


SCENARIOS = {
    "A": {y: ["L5"] if y <= 2011 else (["L7"] if y == 2012 else ["L8"]) for y in YEARS},
    "B": {y: (["L5"] if y <= 1998 else ["L5", "L7"]) if y <= 2011 else (["L7"] if y == 2012 else ["L7", "L8"])
          for y in YEARS},
}
times = pd.DataFrame({(lat, s): [sensor_time(s, y, lat) if (s != "L5" or y <= 2011) and (s != "L8" or y >= 2013)
                                 and (s != "L7" or y >= 1999) else np.nan for y in YEARS]
                      for lat in LATS for s in ("L5", "L7", "L8")}, index=YEARS)
times.to_csv(OUT / "overpass_local_time_by_year.csv")
display((times[33.0] * 1).round(3).T)

# ## 3 c curves: grass (301) and forest
#
# Grass stratum 301 = WorldCover grass on slopes 5-25 deg, the class closest to Xie's pixels. Central c = median of the
# six tiles per band; range = each tile's own (red, nir) pair.

models = {t: topocorr.load_model(TP / t / "model_density_tm.json") for t in TILES}
ZGRID = np.array([15.0, 20.0, 25.0, 30.0, 35.0, 40.0])
rows = []
for t, m in models.items():
    st = pd.read_csv(TP / t / f"{t}_v2_static_points.csv")
    fcodes = sorted({int(c) for c in st["stratum"] if int(c) // 10 in P.FOREST_GROUPS and int(c) in m.codes})
    for band in ("red", "nir"):
        cur = m.curve(band, 301)
        rows.append({"tile": t, "cover": "grass 301", "band": band, "zmin": cur.zmin, "zmax": cur.zmax,
                     **{f"z{z:.0f}": float(m.c(band, 301, z)) for z in ZGRID}})
        fc = np.nanmedian([[m.c(band, c, z) for z in ZGRID] for c in fcodes], axis=0)
        rows.append({"tile": t, "cover": "forest (median of strata)", "band": band, "zmin": np.nan, "zmax": np.nan,
                     **{f"z{z:.0f}": v for z, v in zip(ZGRID, fc)}})
ctab = pd.DataFrame(rows)
ctab.to_csv(OUT / "c_curves_grass_forest.csv", index=False)
display(ctab.round(3))


def grass_c(band, zen, tile=None):
    """Grass 301 c at zenith(s): one tile's curve, or the median of the six tiles."""
    zen = np.atleast_1d(np.asarray(zen, float))
    if tile is not None:
        return np.asarray(models[tile].c(band, 301, zen), float)
    return np.nanmedian([np.asarray(models[t].c(band, 301, zen), float) for t in TILES], axis=0)


def forest_c(tile, band, zen):
    st = pd.read_csv(TP / tile / f"{tile}_v2_static_points.csv")
    m = models[tile]
    codes = sorted({int(c) for c in st["stratum"] if int(c) // 10 in P.FOREST_GROUPS and int(c) in m.codes})
    return np.nanmedian([np.asarray(m.c(band, c, zen), float) for c in codes], axis=0)

# Grass curve diagnostics: per tile the grass 301 points in the tile sample, the summer
# images (zenith <= 35 deg, about the July-August range of the plateau) with a usable stage-1 fit, their median pixel
# count, the per-image c of red and NIR (median and interquartile range), the share of summer images with
# c_red < c_nir (both bands usable), the curve's images, outliers and between-image scatter (tau), its standard error at
# 25 deg (from the coefficient covariance) and c_red - c_nir of the curves at 25 deg.

def curve_se(cur, z):
    t = (np.clip(z, cur.zmin, cur.zmax) - cur.center) / cur.scale
    v = np.array([1.0, t, t * t])
    return float(np.sqrt(v @ np.asarray(cur.cov) @ v))


grows = []
for t, m in models.items():
    st = pd.read_csv(TP / t / f"{t}_v2_static_points.csv")
    fr, fn = m.image_fits("red", 301), m.image_fits("nir", 301)
    summer = fr["zenith"] <= 35
    ur, un = summer & fr["usable"], summer & fn["usable"]
    both = ur & un
    cr_, cn_ = m.curve("red", 301), m.curve("nir", 301)
    grows.append({"tile": t, "grass 301 points": int((st["stratum"].astype(int) == 301).sum()),
                  "summer images (red/nir usable)": f"{int(ur.sum())}/{int(un.sum())}",
                  "median pixels per image": float(np.median(fr["count"][ur])) if ur.any() else np.nan,
                  "c_red per image median": float(np.median(fr["c"][ur])) if ur.any() else np.nan,
                  "c_red IQR": f"{np.percentile(fr['c'][ur], 25):.2f} to {np.percentile(fr['c'][ur], 75):.2f}" if ur.any() else "",
                  "c_nir per image median": float(np.median(fn["c"][un])) if un.any() else np.nan,
                  "c_nir IQR": f"{np.percentile(fn['c'][un], 25):.2f} to {np.percentile(fn['c'][un], 75):.2f}" if un.any() else "",
                  "share c_red < c_nir (summer images)": float(np.mean(fr["c"][both] < fn["c"][both])) if both.any() else np.nan,
                  "curve images red/nir": f"{cr_.n_images}/{cn_.n_images}",
                  "curve outliers red/nir": f"{cr_.n_outliers}/{cn_.n_outliers}",
                  "tau red/nir": f"{cr_.tau:.3f}/{cn_.tau:.3f}",
                  "zmin red/nir": f"{cr_.zmin:.1f}/{cn_.zmin:.1f}",
                  "se c(25) red/nir": f"{curve_se(cr_, 25):.3f}/{curve_se(cn_, 25):.3f}",
                  "curve c_red - c_nir at 25": float(m.c("red", 301, 25.0) - m.c("nir", 301, 25.0))})
gdiag = pd.DataFrame(grows).set_index("tile")
gdiag.to_csv(OUT / "grass_c_diagnostics.csv")
with pd.option_context("display.max_columns", 30, "display.width", 250):
    display(gdiag.round(3))
print("c_red < c_nir on the curves at 15-35 deg at every tile:",
      bool(all((np.array([models[t].c("red", 301, z) for z in (15, 20, 25, 30, 35)])
                < np.array([models[t].c("nir", 301, z) for z in (15, 20, 25, 30, 35)])).all() for t in TILES)))
for t, r in gdiag.iterrows():
    put(f"grass_crn_diff25_{t}", r["curve c_red - c_nir at 25"], "c units", "grass 301 curves, c_red - c_nir at 25 deg",
        "analyses/method-paper/tables/xie_viability/grass_c_diagnostics.csv")
    put(f"grass_share_cred_lt_cnir_{t}", r["share c_red < c_nir (summer images)"], "fraction",
        "summer images (zenith <= 35) with usable red and NIR stage-1 fits, share with c_red < c_nir",
        "analyses/method-paper/tables/xie_viability/grass_c_diagnostics.csv")

# ## 4 Forest cross-check (before any grassland number)
#
# **4a. The check fixed in the plan**: the ideal-slope code with each tile's actual Landsat 5 images (all seasons), ideal
# slope = median slope of the stable W and E forest points, class-mean aspects, tile-median NDVI, c = median of the
# tile's forest strata curves, OLS with two harmonics, against Table 3's Landsat 5 predicted NDVI artefact. Pass: positive
# at all six tiles and within a factor of two. It failed on the first run (outputs kept below); 4b and 4c find why.

t3 = pd.read_csv(ROOT / "analyses" / "method-paper" / "tables" / "paper" / "table3_west_minus_east.csv")
t3 = t3[(t3["sensor_period"] == "L5") & (t3["index"] == "ndvi") & (t3["kind"] == "predicted artefact")]
t3 = t3.drop_duplicates("tile").set_index("tile")["w_minus_e_1e3_per_decade"]
WA, EA = X.class_aspects(X.WEST), X.class_aspects(X.EAST)
tile_data, frows = {}, []
for tile in tqdm(TILES, desc="4a forest tiles"):
    d = P.load(TP, tile)
    pts = d["pts"]
    sf = P.stable_forest(pts) & (pts["slope"] >= 10)
    west = sf & (pts["aspect"] >= X.WEST[0]) & (pts["aspect"] < X.WEST[1])
    east = sf & (pts["aspect"] >= X.EAST[0]) & (pts["aspect"] < X.EAST[1])
    we = west | east
    month = pd.to_datetime(d["time_ms"], unit="ms").month.values
    summer = np.isin(month, (7, 8)) if pts["lat"].mean() > 0 else np.isin(month, (1, 2))
    tile_data[tile] = (d, west, east, summer)
    l5i = np.flatnonzero((d["sensor"] == "L5") & d["usable"][:, we].any(axis=1))
    slope = float(np.median(pts["slope"][we]))
    with np.errstate(all="ignore"):
        nd = (d["data"]["nir"] - d["data"]["red"]) / (d["data"]["nir"] + d["data"]["red"])
    ndvi0 = float(np.nanmedian(np.where(d["usable"][l5i][:, we], nd[l5i][:, we], np.nan)))
    zen, azi, yrs = d["zen"][l5i], d["azi"][l5i], d["years"][l5i]
    cr, cn = forest_c(tile, "red", zen), forest_c(tile, "nir", zen)
    series = {}
    for name, asp in (("W", WA), ("E", EA)):
        ci = G.cos_incidence(zen[:, None], azi[:, None], slope, asp[None, :])
        series[name] = (X.ndvi_slope(ndvi0, ci, zen[:, None], cr[:, None], cn[:, None]) - ndvi0).mean(axis=1)
    tw = G.season_removed_slope(yrs, series["W"]) * 1e4
    te = G.season_removed_slope(yrs, series["E"]) * 1e4
    frows.append({"tile": tile, "images": len(l5i), "slope": slope, "ndvi_flat": ndvi0,
                  "min ideal cos i (W)": float(G.cos_incidence(zen, azi, slope, 270.0).min()),
                  "model W - E": tw - te, "Table 3 predicted": float(t3[tile]), "ratio": (tw - te) / float(t3[tile])})
fx = pd.DataFrame(frows).set_index("tile")
fx.to_csv(OUT / "forest_crosscheck_d136.csv")
display(fx.round(3))
forest_pass = bool((fx["model W - E"] > 0).all() and fx["ratio"].between(0.5, 2.0).all())
print("4a, check fixed in the plan:", "PASS" if forest_pass else "FAIL")
put("forest_d136_ratio_min", fx["ratio"].min(), "ratio", "4a: all-season ideal slope / Table 3 Landsat 5 predicted "
    "NDVI artefact, minimum over six tiles", "analyses/method-paper/tables/xie_viability/forest_crosscheck_d136.csv")
put("forest_d136_ratio_max", fx["ratio"].max(), "ratio", "as forest_d136_ratio_min, maximum",
    "analyses/method-paper/tables/xie_viability/forest_crosscheck_d136.csv")

# **4b. Is the code right?** The same F and NDVI code on the real stable forest points (each point's slope, aspect,
# stratum c and flat levels; usable all-season Landsat 5 observations; Theil-Sen, two harmonics) against topocorr's own
# `diagnose_pixel` drift trend on the same observations and against Table 3 (whose observation mask also required the
# cross-validated correction to succeed, so it can differ slightly).

brows = []
for tile in tqdm(TILES, desc="4b point reconstruction"):
    d, west, east, summer = tile_data[tile]
    tr = X.forest_point_trends(d, models[tile], d["sensor"] == "L5", west, east, with_diagnose=True)
    brows.append({"tile": tile, "points W/E": f"{tr['W'].size}/{tr['E'].size}", "this code": X.w_minus_e_medians(tr),
                  "diagnose_pixel": X.w_minus_e_medians(tr, "_diag"), "Table 3": float(t3[tile]),
                  "max abs point difference": float(np.max(np.abs(np.r_[tr["W"] - tr["W_diag"], tr["E"] - tr["E_diag"]])))})
fb = pd.DataFrame(brows).set_index("tile")
fb.to_csv(OUT / "forest_point_reconstruction.csv")
display(fb)
put("forest_point_reconstruction_maxdiff", fb["max abs point difference"].max(), "NDVI per year",
    "4b: largest per-point difference between this code and topocorr diagnose_pixel drift_trend, six tiles",
    "analyses/method-paper/tables/xie_viability/forest_point_reconstruction.csv")

# **4c. Summer, like for like, and which ingredient matters.** Landsat 5 July-August images (January-February at Huilo
# Huilo), points with at least 8 usable observations, one harmonic. Columns: the real points; the points with the
# tile-median forest c instead of their stratum's c; with the median slope; with the tile NDVI; with all three; and the
# ideal slope with class-mean aspects (the model used for grassland) on the same images. Pass rule set before the run:
# same sign as the real points at every tile and within a factor of two.

crows = []
for tile in tqdm(TILES, desc="4c summer"):
    d, west, east, summer = tile_data[tile]
    sel = (d["sensor"] == "L5") & summer
    kw = dict(harmonics=1, min_obs=8)
    res = {"points": X.w_minus_e_medians(X.forest_point_trends(d, models[tile], sel, west, east, **kw)),
           "median c": X.w_minus_e_medians(X.forest_point_trends(d, models[tile], sel, west, east, c_mode="median", **kw)),
           "median slope": X.w_minus_e_medians(X.forest_point_trends(d, models[tile], sel, west, east, slope_mode="median", **kw)),
           "tile NDVI": X.w_minus_e_medians(X.forest_point_trends(d, models[tile], sel, west, east, ndvi_mode="tile", **kw)),
           "all three": X.w_minus_e_medians(X.forest_point_trends(d, models[tile], sel, west, east, c_mode="median",
                                                                  slope_mode="median", ndvi_mode="tile", **kw))}
    we = west | east
    imgs = sel & d["usable"][:, we].any(axis=1)
    pts = d["pts"]
    slope = float(np.median(pts["slope"][we]))
    with np.errstate(all="ignore"):
        nd = (d["data"]["nir"] - d["data"]["red"]) / (d["data"]["nir"] + d["data"]["red"])
    ndvi0 = float(np.nanmedian(np.where(d["usable"][imgs][:, we], nd[imgs][:, we], np.nan)))
    z, a, y = d["zen"][imgs], d["azi"][imgs], d["years"][imgs]
    cr, cn = forest_c(tile, "red", z), forest_c(tile, "nir", z)
    ser = {s_: (X.ndvi_slope(ndvi0, G.cos_incidence(z[:, None], a[:, None], slope, asp[None, :]), z[:, None],
                             cr[:, None], cn[:, None]) - ndvi0).mean(axis=1) for s_, asp in (("W", WA), ("E", EA))}
    res["ideal slope"] = (X.theil_sen_deseasonalised(y, ser["W"], 1) - X.theil_sen_deseasonalised(y, ser["E"], 1)) * 1e4
    st = d["pts"]["stratum"].astype(int)
    codes = sorted({int(c) for c in st[we] if int(c) in models[tile].codes})
    diffs = [float(np.median(models[tile].c("red", c, z) - models[tile].c("nir", c, z))) for c in codes]
    crows.append({"tile": tile, "summer images": int(imgs.sum()), **res,
                  "ideal / points": res["ideal slope"] / res["points"],
                  "strata c_red - c_nir range": f"{min(diffs):+.2f} to {max(diffs):+.2f}",
                  "median-curve c_red - c_nir": float(np.median(cr - cn))})
fc4 = pd.DataFrame(crows).set_index("tile")
fc4.to_csv(OUT / "forest_summer_like_for_like.csv")
with pd.option_context("display.max_columns", 30, "display.width", 250):
    display(fc4.round(3))
same = bool((np.sign(fc4["ideal slope"]) == np.sign(fc4["points"])).all())
within = bool(fc4["ideal / points"].between(0.5, 2.0).all())
print("4c summer like-for-like:", "PASS" if same and within else "FAIL", {"same sign": same, "within x2": within})
print("largest change from the real points, by ingredient (1e-3 per decade):",
      {k: round(float((fc4[k] - fc4["points"]).abs().max()), 3) for k in ("median c", "median slope", "tile NDVI")})
for tile, r in fc4.iterrows():
    put(f"forest_summer_points_{tile}", r["points"], "1e-3 NDVI per decade", "4c: summer Landsat 5, real points",
        "analyses/method-paper/tables/xie_viability/forest_summer_like_for_like.csv")
    put(f"forest_summer_ideal_{tile}", r["ideal slope"], "1e-3 NDVI per decade",
        "4c: summer Landsat 5, ideal slope, tile-median forest c", "analyses/method-paper/tables/xie_viability/forest_summer_like_for_like.csv")

# **Reading of section 4.** 4b shows the code reproduces topocorr's drift trend point by point, so the F and
# NDVI code is right. The planned check (4a) compared unlike quantities: one ideal 32-36 deg slope through every season
# and without masks, against per-point trends that drop shadowed and low-sun observations; in winter scenes cos i of
# the ideal west slope reaches zero or below and the NDVI ratio diverges. In summer (4c) the median slope and the tile
# NDVI change the result little; replacing each stratum's c by one median curve changes it most, because the NDVI
# artefact follows c_red - c_nir, which differs in sign between forest strata. The grassland results below are therefore
# shown for each tile's own grass curve pair and on the c_red - c_nir axis; the planned median-curve central case is
# kept and reported as such.

# ## 5 Grassland: central case and sensitivity
#
# Per year: candidates = the scenario's sensors at the date(s); per aspect the slope NDVI of each candidate; mixing =
# equal-weight mean (central) or maximum over candidates; then the class mean (or centre / mirrored edges); trend =
# OLS on year. Scenario A: L5 1991-2011, L7 2012, L8 2013-2020. Scenario B: every operating sensor (L5 + L7 1999-2011,
# L7 + L8 2013-2020).

ASPECTS = {"class": (WA, EA), "centre": (np.array([270.0]), np.array([90.0])),
           "edge 225/135": (np.array([225.0]), np.array([135.0])), "edge 315/45": (np.array([315.0]), np.array([45.0]))}
DATE_SETS = {"1 Jul": ["1 Jul"], "1 Aug": ["1 Aug"], "31 Aug": ["31 Aug"], "max of 3 dates": list(DATES)}

sun_cache = {}


def sun_at(sensor, year, lat, date, shift):
    key = (sensor, year, lat, date, shift, L7_VARIANT)
    if key not in sun_cache:
        m, dd = DATES[date]
        sun_cache[key] = X.sun(lat, LON, int(year), m, dd, sensor_time(sensor, int(year), lat, shift))
    return sun_cache[key]


c_cache = {}


def c_at(sensor, year, lat, date, shift, tile=None):
    """Grass c (red, nir) at the zenith of that overpass: the six-tile median or one tile's curves."""
    key = (sensor, year, lat, date, shift, tile, L7_VARIANT)
    if key not in c_cache:
        z, _ = sun_at(sensor, year, lat, date, shift)
        c_cache[key] = (float(grass_c("red", z, tile)[0]), float(grass_c("nir", z, tile)[0]))
    return c_cache[key]


def annual(lat, slope, ndvi, scenario, dates, aspect, mix, shift, c_tile=None, c_fixed=None, years=YEARS):
    """Annual class-mean NDVI artefact on W and E slopes and the GAI artefact."""
    wa, ea = ASPECTS[aspect]
    out = {"W": [], "E": [], "GAI": []}
    for y in years:
        cand = {"W": [], "E": []}
        for s in SCENARIOS[scenario][y] if scenario != "L5" else ["L5"]:
            for dname in dates:
                z, a = sun_at(s, y, lat, dname, shift)
                cr, cn = c_fixed if c_fixed is not None else c_at(s, y, lat, dname, shift, c_tile)
                for side, asp in (("W", wa), ("E", ea)):
                    ci = G.cos_incidence(z, a, slope, asp)
                    cand[side].append(X.ndvi_slope(ndvi, ci, z, cr, cn))
        vals = {}
        for side in ("W", "E"):
            arr = np.array(cand[side])  # candidates x aspects
            vals[side] = (arr.mean(axis=0) if mix == "mean" else arr.max(axis=0)).mean()
            out[side].append(vals[side] - ndvi)
        out["GAI"].append(vals["W"] / vals["E"] - 1)
    return {k: np.array(v) for k, v in out.items()}


def trends(series, years=YEARS):
    w, e = X.ols_per_year(years, series["W"]), X.ols_per_year(years, series["E"])
    return {"W": w * 1e4, "E": e * 1e4, "W - E": (w - e) * 1e4, "GAI per year": X.ols_per_year(years, series["GAI"])}


central = {}
for sc in ("A", "B"):
    s = annual(CENTRAL["lat"], CENTRAL["slope"], CENTRAL["ndvi"], sc, ["1 Aug"], "class", "mean", 0)
    central[sc] = {**trends(s), "series": s}
l5s = annual(CENTRAL["lat"], CENTRAL["slope"], CENTRAL["ndvi"], "L5", ["1 Aug"], "class", "mean", 0,
             years=np.arange(1991, 2012))
l5_only = trends(l5s, np.arange(1991, 2012))
ctr = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in {**central, "L5 only 1991-2011": l5_only}.items()}).T
ctr["share of Xie (%)"] = ctr["W - E"] / (X.XIE_DIFF_PER_DECADE * 1e3) * 100
ctr["GAI share of Xie (%)"] = ctr["GAI per year"] / X.XIE_GAI_PER_YEAR * 100
display(ctr.round(4))
ctr.to_csv(OUT / "central_case.csv")
pd.DataFrame({f"{sc} {k}": central[sc]["series"][k] for sc in ("A", "B") for k in ("W", "E", "GAI")},
             index=YEARS).to_csv(OUT / "central_case_annual.csv")

grid = []
combos = list(product(("A", "B"), LATS, SLOPES, NDVIS, DATE_SETS, ASPECTS, ("mean", "max"), (0, -10, 10)))
for sc, lat, slope, ndvi, dset, asp, mix, shift in tqdm(combos, desc="sensitivity grid"):
    t = trends(annual(lat, slope, ndvi, sc, DATE_SETS[dset], asp, mix, shift))
    grid.append({"scenario": sc, "lat": lat, "slope": slope, "ndvi": ndvi, "dates": dset, "aspect": asp, "mix": mix,
                 "shift_min": shift, **t})
grid = pd.DataFrame(grid)
grid.to_csv(OUT / "sensitivity_grid_fitted_c.csv", index=False)
print(f"{len(grid)} cases; W - E (1e-3 per decade) over the grid with fitted c:")
display(grid.groupby("scenario")["W - E"].describe().round(4))
display(grid.groupby(["scenario", "aspect"])["W - E"].agg(["min", "median", "max"]).round(4))
display(grid.groupby(["scenario", "slope"])["W - E"].agg(["min", "median", "max"]).round(4))
display(grid.groupby(["scenario", "ndvi"])["W - E"].agg(["min", "median", "max"]).round(4))
display(grid.groupby(["scenario", "dates", "mix"])["W - E"].agg(["min", "median", "max"]).round(4))
display(grid.groupby(["scenario", "shift_min"])["W - E"].agg(["min", "median", "max"]).round(4))

# c sensitivity at the central conditions: (a) each tile's own fitted grass (red, nir) pair; (b) a grid of fixed
# c_red and c_nir, reported against c_red - c_nir (NDVI cancels the illumination factor when the two are equal).

ct = []
for sc in ("A", "B"):
    for tile in TILES:
        t = trends(annual(33.0, 15.0, 0.4, sc, ["1 Aug"], "class", "mean", 0, c_tile=tile))
        z, _ = sun_at("L5", 2000, 33.0, "1 Aug", 0)
        ct.append({"scenario": sc, "tile": tile, "c_red@L5 2000": float(grass_c("red", z, tile)[0]),
                   "c_nir@L5 2000": float(grass_c("nir", z, tile)[0]), **t})
ct = pd.DataFrame(ct)
ct.to_csv(OUT / "c_tile_pairs_central.csv", index=False)
display(ct.round(4))

CVALS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
cg = []
for sc, cr, cn in tqdm(list(product(("A", "B"), CVALS, CVALS)), desc="c grid"):
    t = trends(annual(33.0, 15.0, 0.4, sc, ["1 Aug"], "class", "mean", 0, c_fixed=(cr, cn)))
    cg.append({"scenario": sc, "c_red": cr, "c_nir": cn, "c_red - c_nir": cr - cn, **t})
cg = pd.DataFrame(cg)
cg.to_csv(OUT / "c_grid_central.csv", index=False)
display(cg.pivot_table(index="c_red", columns="c_nir", values="W - E", aggfunc="first").round(3)
        .rename_axis(index="c_red (scenario A)", columns="c_nir"))
need = 1.25
hit = cg[cg["W - E"] >= need]
print(f"c pairs reaching the go threshold ({need} x 1e-3 per decade):",
      "none" if hit.empty else hit[["scenario", "c_red", "c_nir", "W - E"]].round(3).to_dict("records"))
print("W - E is positive only where c_red > c_nir:",
      bool(((cg["W - E"] > 0) == (cg["c_red - c_nir"] > 0)).loc[cg["c_red - c_nir"] != 0].all()))

# **Results on the c_red - c_nir axis** (central conditions: NDVI 0.4, 15 deg, 33 N, 1 August, class-mean aspects,
# equal-weight mixing). Rows: the fixed-c grid, each tile's own grass curve pair (marked, c at the central zenith of
# Landsat 5 in 2000) and the six-tile median curves (planned central case), sorted by c_red - c_nir. Go threshold:
# +1.25 x 1e-3 per decade; Xie: +5.0.

z0, _ = sun_at("L5", 2000, 33.0, "1 Aug", 0)
axis_rows = []
for _, r in cg[cg.scenario == "A"].iterrows():
    rb = cg[(cg.scenario == "B") & (cg.c_red == r.c_red) & (cg.c_nir == r.c_nir)].iloc[0]
    axis_rows.append({"source": "grid", "c_red": r.c_red, "c_nir": r.c_nir, "W - E A": r["W - E"], "W - E B": rb["W - E"]})
for tile in TILES:
    ra = ct[(ct.scenario == "A") & (ct.tile == tile)].iloc[0]
    rb = ct[(ct.scenario == "B") & (ct.tile == tile)].iloc[0]
    axis_rows.append({"source": f"tile curve: {tile}", "c_red": ra["c_red@L5 2000"], "c_nir": ra["c_nir@L5 2000"],
                      "W - E A": ra["W - E"], "W - E B": rb["W - E"]})
axis_rows.append({"source": "six-tile median curves (planned central)", "c_red": float(grass_c("red", z0)[0]),
                  "c_nir": float(grass_c("nir", z0)[0]), "W - E A": central["A"]["W - E"], "W - E B": central["B"]["W - E"]})
ax = pd.DataFrame(axis_rows)
ax["c_red - c_nir"] = ax["c_red"] - ax["c_nir"]
for sc in ("A", "B"):
    ax[f"share {sc} (%)"] = ax[f"W - E {sc}"] / (X.XIE_DIFF_PER_DECADE * 1e3) * 100
ax = ax.sort_values("c_red - c_nir")[["c_red - c_nir", "source", "c_red", "c_nir", "W - E A", "W - E B", "share A (%)", "share B (%)"]]
ax.to_csv(OUT / "results_c_axis_central.csv", index=False)
with pd.option_context("display.max_rows", 100, "display.width", 250):
    display(ax.round(3))
tiles_ax = ax[ax.source.str.startswith("tile")]
print("tile curves: c_red - c_nir", round(tiles_ax["c_red - c_nir"].min(), 3), "to", round(tiles_ax["c_red - c_nir"].max(), 3),
      "; W - E (A)", round(tiles_ax["W - E A"].min(), 3), "to", round(tiles_ax["W - E A"].max(), 3),
      "; (B)", round(tiles_ax["W - E B"].min(), 3), "to", round(tiles_ax["W - E B"].max(), 3))
need = ax[(ax["W - E A"] >= 1.25) | (ax["W - E B"] >= 1.25)]
print("smallest c_red - c_nir reaching the go threshold in either scenario:",
      None if need.empty else round(float(need["c_red - c_nir"].min()), 3))

# Why the tile curves do not follow the fixed-c sign rule: c(theta_z) changes as the overpass moves the sun, and
# dF/dc = (cos z - cos i) / (cos z + c)^2 has opposite signs on the dim and the bright slope, so a zenith-dependent c adds
# a term of its own. Check: each tile's pair with c held at its value at the central zenith (no zenith dependence), the
# zenith range of the plateau runs, and each curve's lower fitted limit (below it the curve is held constant).

zs = [sun_at(s, int(y), 33.0, "1 Aug", 0)[0] for y in YEARS for s in SCENARIOS["B"][y]]
print(f"central runs (33 N, 1 Aug): sun zenith {min(zs):.1f} to {max(zs):.1f} deg")
hold = []
for tile in TILES:
    cr0, cn0 = float(grass_c("red", z0, tile)[0]), float(grass_c("nir", z0, tile)[0])
    row = {"tile": tile, "zmin red/nir": f"{models[tile].curve('red', 301).zmin:.1f}/{models[tile].curve('nir', 301).zmin:.1f}",
           "c_red(z0)": cr0, "c_nir(z0)": cn0, "c_red - c_nir": cr0 - cn0,
           "dc_nir/dz over the runs (per deg)": float((grass_c("nir", max(zs), tile)[0] - grass_c("nir", min(zs), tile)[0])
                                                     / (max(zs) - min(zs))),
           "dc_red/dz over the runs (per deg)": float((grass_c("red", max(zs), tile)[0] - grass_c("red", min(zs), tile)[0])
                                                     / (max(zs) - min(zs)))}
    for sc in ("A", "B"):
        row[f"W - E {sc}, curve"] = float(ct[(ct.scenario == sc) & (ct.tile == tile)]["W - E"].iloc[0])
        row[f"W - E {sc}, c held"] = trends(annual(33.0, 15.0, 0.4, sc, ["1 Aug"], "class", "mean", 0, c_fixed=(cr0, cn0)))["W - E"]
    hold.append(row)
hold = pd.DataFrame(hold).set_index("tile")
hold.to_csv(OUT / "c_tile_pairs_held.csv")
with pd.option_context("display.max_columns", 30, "display.width", 250):
    display(hold.round(4))
for tile, r in hold.iterrows():
    for sc in ("A", "B"):
        put(f"ctile_{tile}_{sc}_curve", r[f"W - E {sc}, curve"], "1e-3 NDVI per decade",
            f"central conditions, {tile} grass 301 curves (zenith-dependent c), scenario {sc}",
            "analyses/method-paper/tables/xie_viability/c_tile_pairs_held.csv")
        put(f"ctile_{tile}_{sc}_held", r[f"W - E {sc}, c held"], "1e-3 NDVI per decade",
            f"central conditions, {tile} grass c held at the central-zenith value, scenario {sc}",
            "analyses/method-paper/tables/xie_viability/c_tile_pairs_held.csv")

# ## 5d Addendum: negative c, held curves and where the central value comes from
#
# Three checks after the review of the first report. (i) Each tile's grass curves over the zeniths of the runs: is the
# curve fitted there or held at its end value (below zmin), and is c >= 0 throughout? topocorr's drift trend and
# `drift_correction.py` skip points whose c is negative; the grassland calculation above did not. (ii) The central case
# with that rule: only tiles whose red and NIR curves stay >= 0 over the runs, each on its own and as their median.
# (iii) The central annual series by era: which sensor step carries the trend.

era_sensor = {"L5 1991-1996": ("L5", range(1991, 1997)), "L5 2006-2011": ("L5", range(2006, 2012)),
              "L7 1999-2017": ("L7", range(1999, 2018)), "L7 2018-2020": ("L7", range(2018, 2021)),
              "L8 2013-2020": ("L8", range(2013, 2021))}
zr = {e: [sun_at(s, y, 33.0, "1 Aug", 0)[0] for y in yrs] for e, (s, yrs) in era_sensor.items()}
cov = []
for tile in TILES:
    m = models[tile]
    row = {"tile": tile}
    for band in ("red", "nir"):
        zmin = m.curve(band, 301).zmin
        row[f"zmin {band}"] = zmin
        row[f"c_{band} min over runs"] = float(np.min(grass_c(band, np.linspace(min(zs), max(zs), 50), tile)))
    for e, zz in zr.items():
        row[f"{e}: zenith"] = f"{min(zz):.1f}-{max(zz):.1f}"
        row[f"{e}: curve"] = "fitted" if min(zz) >= max(row["zmin red"], row["zmin nir"]) else (
            "held" if max(zz) <= min(row["zmin red"], row["zmin nir"]) else "partly held")
    row["c >= 0 over runs"] = bool(row["c_red min over runs"] >= 0 and row["c_nir min over runs"] >= 0)
    row["W - E A, own curve"] = float(ct[(ct.scenario == "A") & (ct.tile == tile)]["W - E"].iloc[0])
    row["W - E B, own curve"] = float(ct[(ct.scenario == "B") & (ct.tile == tile)]["W - E"].iloc[0])
    cov.append(row)
cov = pd.DataFrame(cov).set_index("tile")
cov.to_csv(OUT / "grass_curve_coverage.csv")
with pd.option_context("display.max_columns", 40, "display.width", 300):
    display(cov)
ok_tiles = [t for t in TILES if cov.loc[t, "c >= 0 over runs"]]
print("tiles whose grass curves stay >= 0 over the runs:", ok_tiles)


def annual_cfun(sc, cfun, lat=33.0, slope=15.0, ndvi=0.4, date="1 Aug", years=YEARS):
    """As annual() at the central conditions, with c from a function of zenith."""
    out = {"W": [], "E": [], "GAI": []}
    for y in years:
        cand = {"W": [], "E": []}
        for s in SCENARIOS[sc][y] if sc != "L5" else ["L5"]:
            z, a = sun_at(s, y, lat, date, 0)
            cr, cn = cfun(z)
            for side, asp in (("W", WA), ("E", EA)):
                cand[side].append(X.ndvi_slope(ndvi, G.cos_incidence(z, a, slope, asp), z, cr, cn))
        vals = {side: np.array(cand[side]).mean(axis=0).mean() for side in ("W", "E")}
        for side in ("W", "E"):
            out[side].append(vals[side] - ndvi)
        out["GAI"].append(vals["W"] / vals["E"] - 1)
    return {k: np.array(v) for k, v in out.items()}


def median_of(tiles):
    return lambda z: tuple(float(np.nanmedian([models[t].c(b, 301, z) for t in tiles])) for b in ("red", "nir"))


rule = []
for sc in ("A", "B"):
    for label, tiles in (("six-tile median (planned central)", TILES), ("median of tiles with c >= 0", ok_tiles)):
        t = trends(annual_cfun(sc, median_of(tiles)))
        rule.append({"scenario": sc, "curves": label, "tiles": ", ".join(tiles), **t})
    for tile in ok_tiles:
        t = trends(annual_cfun(sc, median_of([tile])))
        rule.append({"scenario": sc, "curves": f"own curve: {tile}", "tiles": tile, **t})
rule = pd.DataFrame(rule)
rule["share of Xie (%)"] = rule["W - E"] / (X.XIE_DIFF_PER_DECADE * 1e3) * 100
rule.to_csv(OUT / "central_with_c_rule.csv", index=False)
with pd.option_context("display.width", 250):
    display(rule.round(4))

ann = pd.read_csv(OUT / "central_case_annual.csv", index_col=0)
eras = {"1991-1998": (1991, 1998), "1999-2011": (1999, 2011), "2012": (2012, 2012), "2013-2017": (2013, 2017),
        "2018-2020": (2018, 2020)}
dec = pd.DataFrame({sc: {e: float((ann.loc[a:b, f"{sc} W"] - ann.loc[a:b, f"{sc} E"]).mean()) * 1e3 for e, (a, b) in eras.items()}
                    for sc in ("A", "B")})
dec.index.name = "years (mean W - E artefact, 1e-3 NDVI)"
dec.to_csv(OUT / "central_by_era.csv")
display(dec.round(3))
no_l8 = {sc: trends(annual_cfun(sc, median_of(TILES), years=np.arange(1991, 2013)), np.arange(1991, 2013))["W - E"]
         for sc in ("A", "B")}
print("central, 1991-2012 only (before Landsat 8):", {k: round(v, 3) for k, v in no_l8.items()})

src5d = "analyses/method-paper/tables/xie_viability/"
for _, r in rule.iterrows():
    key = {"six-tile median (planned central)": "median6"}.get(r["curves"], "median_cpos" if r["curves"].startswith("median of")
                                                             else "own_" + r["tiles"])
    put(f"rule_{key}_{r['scenario']}_we", r["W - E"], "1e-3 NDVI per decade",
        f"central conditions, {r['curves']} ({r['tiles']}), scenario {r['scenario']}", src5d + "central_with_c_rule.csv")
for sc in ("A", "B"):
    for e in eras:
        put(f"central_{sc}_level_{e.replace('-', '_')}", dec.loc[e, sc], "1e-3 NDVI",
            f"central case scenario {sc}: mean W - E artefact level in {e}", src5d + "central_by_era.csv")
    put(f"central_{sc}_we_1991_2012", no_l8[sc], "1e-3 NDVI per decade",
        f"central case scenario {sc}, trend over 1991-2012 only (before Landsat 8)", src5d + "central_by_era.csv")

# Landsat 7 after 2017 and the post-2012 time shift, central conditions (median curves): the adopted offset against
# the earlier variant, each with -10, 0 and +10 min on all Landsat 7 and 8 times after 2012. Scenario A uses Landsat 7
# only in 2012, so only the shift changes it.

l7rows = []
for variant in ("adopted", "earlier"):
    L7_VARIANT = variant
    for shift in (-10, 0, 10):
        for sc in ("A", "B"):
            t = trends(annual(33.0, 15.0, 0.4, sc, ["1 Aug"], "class", "mean", shift))
            l7rows.append({"L7 after 2017": variant, "shift_min": shift, "scenario": sc, **t})
L7_VARIANT = "adopted"
l7s = pd.DataFrame(l7rows)
l7s.to_csv(OUT / "landsat7_variant_sensitivity.csv", index=False)
display(l7s.round(4))

# ## 6 Verdict (planned thresholds, signed W - E in Xie's direction)

def band(v):
    if v >= 1.25:
        return "go"
    if v >= 0.5:
        return "discuss"
    return "no-go" + (" (opposite sign)" if v < 0 else "")


verdict = {sc: band(central[sc]["W - E"]) for sc in ("A", "B")}
same = verdict["A"].split()[0] == verdict["B"].split()[0]
final = verdict["A"].split()[0] if same else "discuss"
print({k: f"{central[k]['W - E']:.3f} x 1e-3 per decade -> {v}" for k, v in verdict.items()}, "-> verdict:", final)

src = "analyses/method-paper/tables/xie_viability/"
for sc in ("A", "B"):
    put(f"central_{sc}_we", central[sc]["W - E"], "1e-3 NDVI per decade",
        f"central case scenario {sc}: grass 301 median c, NDVI 0.4, 15 deg, 33 N, 1 Aug, class-mean aspects, equal-weight "
        "mixing, OLS 1991-2020, W minus E", src + "central_case.csv")
    put(f"central_{sc}_share", central[sc]["W - E"] / (X.XIE_DIFF_PER_DECADE * 1e3), "fraction of Xie 5e-3 per decade",
        f"central case scenario {sc} / Xie et al. (2025) W - E", src + "central_case.csv")
    put(f"central_{sc}_gai", central[sc]["GAI per year"], "per year", f"GAI artefact trend, central case scenario {sc}",
        src + "central_case.csv")
    g = grid[grid.scenario == sc]["W - E"]
    put(f"grid_{sc}_we_min", g.min(), "1e-3 NDVI per decade", f"minimum over the fitted-c sensitivity grid, scenario {sc}",
        src + "sensitivity_grid_fitted_c.csv", n=len(g))
    put(f"grid_{sc}_we_max", g.max(), "1e-3 NDVI per decade", f"maximum over the fitted-c sensitivity grid, scenario {sc}",
        src + "sensitivity_grid_fitted_c.csv", n=len(g))
    cts = ct[ct.scenario == sc]["W - E"]
    put(f"ctile_{sc}_we_min", cts.min(), "1e-3 NDVI per decade", f"central conditions, each tile's grass c pair, min, {sc}",
        src + "c_tile_pairs_central.csv", n=len(cts))
    put(f"ctile_{sc}_we_max", cts.max(), "1e-3 NDVI per decade", f"as ctile min, max, {sc}", src + "c_tile_pairs_central.csv")
    cgs = cg[cg.scenario == sc]["W - E"]
    put(f"cgrid_{sc}_we_min", cgs.min(), "1e-3 NDVI per decade", f"central conditions, fixed c grid 0.05-1.5, min, {sc}",
        src + "c_grid_central.csv", n=len(cgs))
    put(f"cgrid_{sc}_we_max", cgs.max(), "1e-3 NDVI per decade", f"as cgrid min, max, {sc}", src + "c_grid_central.csv")
put("l5only_we", l5_only["W - E"], "1e-3 NDVI per decade", "Landsat 5 only, 1991-2011, central conditions, W minus E",
    src + "central_case.csv")

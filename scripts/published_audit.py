"""Plain-script copy of notebooks/36_published_audit.ipynb (same code, same outputs; generated from the
notebook's cells). Run from the project root with the drift-paper Python: python scripts/published_audit.py
"""

from IPython.display import display  # noqa: E402

# # 36 Audit of published Landsat aspect and trend results (local, no Earth Engine)
#
# Plan, extraction rules and verdict rules fixed before any number. For seven published
# studies, the drift artefact the illumination model predicts for their own index, cover, latitude, years, sensors and
# season, compared with the effect they report. Machinery of notebook 35 (`src/drift/xie.py`, unchanged) and
# `src/drift/audit.py`. A plain-script copy, `scripts/published_audit.py`, writes the same outputs. Units: index per
# decade x 1e-3 (TCA: degrees per decade). Run time: a few minutes.

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import topocorr
from tqdm.auto import tqdm

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from drift import audit as A  # noqa: E402
from drift import geometry as G  # noqa: E402
from drift import points as P  # noqa: E402
from drift import register  # noqa: E402
from drift import xie as X  # noqa: E402

TP = ROOT / "Datasets" / "03_analysis_ready" / "tile_points"
OUT = ROOT / "analyses" / "method-paper" / "tables" / "published_audit"
OUT.mkdir(parents=True, exist_ok=True)
REGISTER = ROOT / "logs" / "results_register.csv"
NOTEBOOK = "notebooks/36_published_audit.ipynb"
SRC = "analyses/method-paper/tables/published_audit/"
TILES = P.MID_LATITUDE_TESTABLE
SLOPES = (10.0, 15.0, 20.0, 25.0, 30.0)
LON_TILE = {"kalam": 72.58, "ghandruk": 83.82, "centovalli": 8.60, "hj_andrews": -122.20}


def put(key, value, unit="", method="", source_file="", n=None, lo=None, hi=None):
    register.put(REGISTER, f"audit_{key}", value, unit=unit, ci_low=lo, ci_high=hi, n=n, method=method,
                 source_file=source_file, notebook=NOTEBOOK)

# ## 1 What each study did (main texts; pages of the PDFs in `projects/topocorr related papers`)

ext = pd.DataFrame([
    ("xie", "Xie et al. 2025 GRL", "NDVI", "grassland", "Tibetan Plateau (coordinates not given)", "1991-2020",
     "L5, L7, L8; mix per year not stated", "July-August maximum NDVI", "5-25 deg", "W 225-315, E 45-135",
     "Roy et al. 2016", "W - E trend 0.0040 - 0.0035 per year (p4)"),
    ("chipman", "Chipman et al. 2026 Ecosphere", "NDVI (summer mean for pixel trends; NDVImax by GAM for site trends)",
     "alpine heath (alpine zone)", "44.0-49.0 N; aspect result at NH_PRE 44.27 N, 71.30 W (p3)", "1984-2024 (p8)",
     "L5, L7, L8, L9 C2 L2, all summer images <25 % cloud (p8)", "1 Jun-30 Sep; pixel Mann-Kendall on the summer mean "
     "NDVI per year, no seasonality adjustment (p9, p11)", "not stated for the aspect figure (greening over-represented "
     "on slopes < 15 deg at NH_PRE, p17)", "NE 0-90 over-, NW around 315 under-represented (p18-19, Fig. 9)",
     "regionally tuned empirical adjustment similar to Roy et al. 2016 (p8)",
     "frequency of significant greening cells by aspect; no magnitude. Regional alpine NDVImax +0.018 1984-2024 (p15)"),
    ("baglioni", "Baglioni et al. 2025 Biogeosciences", "NDVI, EVI, TCA (and wetness indices)", "forestline forest",
     "Italian Alps and Apennines (about 38-47 N, not given as numbers)", "1984-2023 (p4)",
     "TM, ETM+, OLI, OLI-2 C2 L2 (p4)", "medoid composite of 1 Jun-30 Sep (p4)", "not stated",
     "no aspect classes", "not stated", "contextual Mann-Kendall tau and share of highly significant pixels "
     "(alpha < 0.005; 28.81 % greenness, p5); no magnitude"),
    ("bayle25", "Bayle et al. 2025 RSEC", "kNDVI, sigma = 0.5 (NIR + red) (p5)", "treeline larch forest",
     "Mercantour, SW Alps (about 44.1 N, 7.1 E; coordinates not given as numbers), > 2000 m", "1984-2023 (p2, p5)",
     "L5, L7, L8 C2 T1 (p4)", "annual maximum after HANTS adjustment (p5)", "not stated",
     "results by aspect and elevation (Fig. 3)", "Berner et al. 2023 / Choler et al. 2024 cross-sensor; Roy et al. "
     "2016 c-factor BRDF to a constant solar zenith (p4)", "0.0031 per year in pixels with significant greening "
     "attributed to forest expansion (p8; 'NDVI/year'); up to 0.005 on north-facing slopes at 2100-2300 m (p7)"),
    ("zou", "Zou et al. 2025 JAG", "NDVImax (0.75 quantile)", "alpine vegetation", "global high mountains",
     "1984-2023 (p3)", "all Landsat C2 T1 (p3)", "May-October (NH) 0.75 quantile (p3)", "not stated",
     "polar 315-45, equatorial 135-225 (NH) (p4)", "not stated (relies on C2 inter-calibration, p3)",
     "polar > equatorial greening trend in 72.59 % of cells (p7); no magnitude. Global mean 0.0024 per year (p4-5)"),
    ("fan", "Fan et al. 2024 GRL", "EVI2 (p5)", "subtropical forest, Southern China", "Southern China (about 22-30 N)",
     "1987-2021 (p4)", "L5 1987-2011, L7 2012, L8 2013-2021 (p4)", "95th annual percentile, all seasons (p5)",
     "not stated", "pairs of neighbouring natural and planted stands; topography 'tested' (SI, not at hand) (p5)",
     "Roy et al. 2016 (p4)", "natural forests 3.28 +/- 1.37 % per decade, planted 3.05; difference 7.0 % (p8)"),
    ("macek", "Macek et al. 2025 ERL", "NDVImax (DOY 151-250)", "sparse natural vegetation (NDVImax rarely > 0.2)",
     "Ladakh 32.4-35.3 N, 75.7-79.2 E (p3)", "2001-2021 (p3; ended 2021 because of the Landsat 7 drift in 2022)",
     "L5 and L7 only (p3)", "annual maximum, DOY 151-250 (p4)", "north-facing slopes > 10 % excluded (p4)",
     "north-facing (NW-NE) excluded", "none (OLI not used)", "greening as a scaled (standardised) coefficient 0.25 at "
     "the lowest elevations (p7); no NDVI units"),
], columns=["key", "paper", "index", "cover", "latitudes", "years", "sensors", "season and compositing", "slopes",
            "aspect classes", "harmonisation", "reported effect"])
ext.to_csv(OUT / "extraction.csv", index=False)
with pd.option_context("display.max_colwidth", 120, "display.width", 250):
    display(ext.set_index("key").T)

# ## 2 Overpass times and flat levels

inv = pd.read_csv(ROOT / "analyses" / "method-paper" / "tables" / "scene_inventory" / "landsat5_scene_inventory.csv.gz")
cen = pd.read_csv(ROOT / "Datasets" / "02_processed" / "wrs2" / "wrs2_centroids.csv")
models = {t: topocorr.load_model(TP / t / "model_density_tm.json") for t in TILES}
offsets = {t: A.tile_offsets(TP, t, LON_TILE[t]) for t in LON_TILE}
display(pd.DataFrame(offsets).T.mul(60).round(2).rename(columns=lambda c: c + " - late L5 (min)"))

# (study, latitude): (longitude window, offset tile)
SITES = {("chipman", 44.27): ((-80, -60), "hj_andrews"), ("baglioni", 46.0): ((6, 14), "centovalli"),
         ("baglioni", 42.0): ((10, 17), "centovalli"), ("bayle25", 44.15): ((5, 10), "centovalli"),
         ("zou", 30.0): ((78, 100), "ghandruk"), ("zou", 46.0): ((5, 15), "centovalli"),
         ("zou", 62.0): ((5, 20), "centovalli"), ("fan", 25.0): ((105, 120), "ghandruk"),
         ("macek", 34.0): ((75, 80), "kalam")}
l5 = {}
rows = []
for (study, lat), (lonw, tile) in SITES.items():
    pl = X.inventory_plateau(inv, cen, lon_range=lonw, lat_range=(lat - 3, lat + 3))
    s = A.l5_times(pl, lat, range(1984, 2012))
    l5[(study, lat)] = s
    rows.append({"study": study, "lat": lat, "scenes": len(pl), "L5 1990-1994 (h)": s.loc[1990:1994].median(),
                 "L5 2006-2011 (h)": s.loc[2006:2011].median(), "offset tile": tile})
ov = pd.DataFrame(rows)
ov.to_csv(OUT / "overpass_inputs.csv", index=False)
display(ov.round(3))

LEVELS = {}
lev_rows = []
for tile, cover in (("centovalli", "forest"), ("ghandruk", "forest"), ("kalam", "grass")):
    lev, n = A.flat_levels(TP, tile, cover)
    LEVELS[(tile, cover)] = lev
    lev_rows.append({"tile": tile, "cover": cover, "points (slope < 10)": n, **{b: lev[b] for b in A.BANDS},
                     **{f"flat {i}": float(A.index(i, lev)) for i in ("ndvi", "kndvi", "evi", "evi2", "tca")}})
levs = pd.DataFrame(lev_rows)
levs.to_csv(OUT / "flat_levels.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    display(levs.round(4))
print("papers' levels: fan EVI2 about 0.47 (natural forests, p7); macek NDVImax rarely > 0.2 (p4); chipman NDVImax "
      "about 0.30 (0.018 is about 6 %, p15); baglioni, bayle25, zou: not stated")

# ## 3 Forest cross-check (notebook 35, 4b, rerun with the unchanged code)

t3 = pd.read_csv(ROOT / "analyses" / "method-paper" / "tables" / "paper" / "table3_west_minus_east.csv")
t3 = t3[(t3["sensor_period"] == "L5") & (t3["index"] == "ndvi") & (t3["kind"] == "predicted artefact")]
t3 = t3.drop_duplicates("tile").set_index("tile")["w_minus_e_1e3_per_decade"]
xrows = []
for tile in tqdm(TILES, desc="forest cross-check"):
    d = P.load(TP, tile)
    pts = d["pts"]
    sf = P.stable_forest(pts) & (pts["slope"] >= 10)
    west = sf & (pts["aspect"] >= 225) & (pts["aspect"] < 315)
    east = sf & (pts["aspect"] >= 45) & (pts["aspect"] < 135)
    tr = X.forest_point_trends(d, models[tile], d["sensor"] == "L5", west, east, with_diagnose=True)
    xrows.append({"tile": tile, "this code": X.w_minus_e_medians(tr), "diagnose_pixel": X.w_minus_e_medians(tr, "_diag"),
                  "Table 3": float(t3[tile]),
                  "max abs point difference": float(np.max(np.abs(np.r_[tr["W"] - tr["W_diag"], tr["E"] - tr["E_diag"]])))})
xc = pd.DataFrame(xrows).set_index("tile")
xc.to_csv(OUT / "forest_crosscheck.csv")
display(xc)
print("forest cross-check:", "PASS" if xc["max abs point difference"].max() == 0 else "FAIL")
put("crosscheck_max_point_diff", xc["max abs point difference"].max(), "NDVI per year",
    "notebook 35 section 4b rerun: largest per-point difference to topocorr diagnose_pixel drift_trend, six tiles",
    SRC + "forest_crosscheck.csv")

# ### 3b Check of the new module against notebook 35
#
# `audit.run_artefact` against `xie.ndvi_slope` for single overpasses (must agree to rounding), and the notebook 35 own-curve
# W - E values (scenario A, 33 N, slope 15 deg, NDVI 0.4, 1 Aug, 1991-2020) recomputed through `audit.py`.

asp_we = {"W": X.class_aspects(X.WEST), "E": X.class_aspects(X.EAST)}
mrows = []
for tile in ("kalam", "ghandruk"):
    m = models[tile]
    for (y, mo, dd, lst) in [(1995, 7, 15, 9.9), (2010, 8, 1, 10.4), (2018, 7, 20, 10.6)]:
        z, a = X.sun(33.0, 0.0, y, mo, dd, lst)
        got = A.run_artefact([(y, [(z, a)])], asp_we, 15.0, A.ndvi_levels(0.30), "ndvi", m, 301)
        cr, cn = float(m.c("red", 301, np.array([z]))[0]), float(m.c("nir", 301, np.array([z]))[0])
        for k, v in asp_we.items():
            want = float(np.mean(X.ndvi_slope(0.30, G.cos_incidence(z, a, 15.0, v), z, cr, cn)) - 0.30)
            mrows.append({"check": "run_artefact vs ndvi_slope", "tile": tile, "case": f"{y}-{mo:02d}-{dd:02d} {k}",
                          "audit.py": got[k][0], "notebook 35": want})
pl33 = X.inventory_plateau(inv, cen)
l5_33 = A.l5_times(pl33, 33.0, range(1991, 2012))
offs_kg = {k: float(np.mean([offsets[t][k] for t in ("kalam", "ghandruk")])) for k in ("L7", "L8")}
runs_x = [(y, [X.sun(33.0, 0.0, y, 8, 1, A.sensor_time("L5" if y <= 2011 else ("L7" if y == 2012 else "L8"), y, l5_33,
                                                        offs_kg))]) for y in range(1991, 2021)]
reg44 = pd.read_csv(REGISTER).set_index("key")["value"]
for tile in ("kalam", "ghandruk", "aizu"):
    art = A.run_artefact(runs_x, asp_we, 15.0, A.ndvi_levels(0.4), "ndvi", models[tile], 301)
    yrs = [r[0] for r in runs_x]
    mrows.append({"check": "notebook 35 own-curve W - E (A), 1e-3 per decade", "tile": tile, "case": "33 N, 1 Aug",
                  "audit.py": (A.trend_per_decade(yrs, art["W"]) - A.trend_per_decade(yrs, art["E"])) * 1e3,
                  "notebook 35": float(reg44[f"xie_viab_ctile_{tile}_A_curve"])})
mc = pd.DataFrame(mrows)
mc["difference"] = mc["audit.py"] - mc["notebook 35"]
mc.to_csv(OUT / "module_check.csv", index=False)
display(mc)
d1 = mc[mc.check == "run_artefact vs ndvi_slope"].difference.abs().max()
put("module_check_max_diff", d1, "NDVI", "audit.run_artefact vs xie.ndvi_slope, single overpasses, Kalam and Ghandruk "
    "grass 301", SRC + "module_check.csv")
print("module check:", "PASS" if d1 < 1e-12 else "FAIL")

# ## 4 Predicted artefacts per study
#
# Per study and latitude: run sets (dates x time variants), qualifying curves per run set (every band fitted over the
# run zeniths, c >= 0), the artefact per curve; central = median over qualifying curves at the central conditions;
# range over curves x dates x time variants x slopes 10-30 deg. Also recorded per run set: the smallest cos i over
# its overpasses and aspects; a second range leaves out run sets with cos i < 0.1 (slopes at or near self-shadow, where
# Eq. 1 has no physical meaning). The planned range and verdicts use all run sets; the second range is a labelled
# sensitivity only.

def aspects_for(contrast):
    if contrast == "NE-NW":
        return {"NE": np.arange(0, 90, 1.0), "NW": np.arange(270, 360, 1.0)}
    if contrast == "P-E":
        return {"P": np.r_[np.arange(315, 360, 1.0), np.arange(0, 45, 1.0)], "E": np.arange(135, 225, 1.0)}
    return {"W": X.class_aspects(X.WEST), "E": X.class_aspects(X.EAST)}


def sensors_of(mix, year):
    if mix == "pooled4":
        return A.operating(("L5", "L7", "L8", "L9"), year)
    if mix == "pooled3":
        return A.operating(("L5", "L7", "L8"), year)
    if mix == "sequential":
        return ["L5"] if year <= 2011 else (["L7"] if year == 2012 else ["L8"])
    if mix == "l5l7":
        return A.operating(("L5", "L7"), year)
    raise ValueError(mix)


DATESETS = {"summer mean": [(6, 15), (7, 15), (8, 15), (9, 15)], "1 Aug": [(8, 1)], "15 Jun": [(6, 15)],
            "15 Jul": [(7, 15)], "15 Aug": [(8, 15)], "15 Sep": [(9, 15)], "1 Jun": [(6, 1)], "1 Jul": [(7, 1)],
            "1 Sep": [(9, 1)], "1 Oct": [(10, 1)]}
STUDIES = {
    "chipman": dict(lats=[44.27], idx=["ndvi"], cover="grass", years=(1984, 2024), mix="pooled4", contrast="NE-NW",
                    central="summer mean", dates=["summer mean"], slope=15.0, levels=("ndvi", 0.30)),
    "baglioni": dict(lats=[46.0, 42.0], idx=["ndvi", "evi", "tca"], cover="forest", years=(1984, 2023), mix="pooled4",
                     contrast="single", central="1 Aug", dates=["15 Jun", "15 Jul", "1 Aug", "15 Aug", "15 Sep"],
                     slope=20.0, levels=("tile", ("centovalli", "forest"))),
    "bayle25": dict(lats=[44.15], idx=["kndvi"], cover="forest", years=(1984, 2023), mix="pooled3", contrast="single",
                    central="1 Aug", dates=["15 Jun", "15 Jul", "1 Aug", "15 Aug", "15 Sep"], slope=20.0,
                    levels=("tile", ("centovalli", "forest"))),
    "zou": dict(lats=[30.0, 46.0, 62.0], idx=["ndvi"], cover="grass", years=(1984, 2023), mix="pooled4", contrast="P-E",
                central="1 Aug", dates=["1 Jun", "1 Jul", "1 Aug", "1 Sep", "1 Oct"], slope=15.0, levels=("ndvi", 0.30)),
    "fan": dict(lats=[25.0], idx=["evi2"], cover="forest", years=(1987, 2021), mix="sequential", contrast="single",
                central="1 Aug", dates=["1 Jun", "1 Jul", "1 Aug", "1 Sep", "1 Oct"], slope=20.0,
                levels=("tile", ("ghandruk", "forest"))),
    "macek": dict(lats=[34.0], idx=["ndvi"], cover="grass", years=(2001, 2021), mix="l5l7", contrast="single",
                  central="1 Aug", dates=["1 Jun", "1 Jul", "1 Aug", "1 Sep"], slope=15.0, levels=("ndvi", 0.15)),
}
TIME_VARIANTS = {"base": (0, 0), "post -10": (-10, 0), "post +10": (10, 0), "pre -10": (0, -10), "pre +10": (0, 10)}


def make_runs(study, lat, dateset, tv):
    cfg = STUDIES[study]
    (_, tile) = SITES[(study, lat)]
    s5, offs = l5[(study, lat)], offsets[tile]
    post, pre = TIME_VARIANTS[tv]
    runs = []
    for y in range(cfg["years"][0], cfg["years"][1] + 1):
        cand = []
        for sen in sensors_of(cfg["mix"], y):
            lst = A.sensor_time(sen, y, s5, offs, post, pre)
            for (m, dd) in DATESETS[dateset]:
                cand.append(X.sun(lat, 0.0, y, m, dd, lst))
        runs.append((y, cand))
    return runs


records = []
for study, cfg in STUDIES.items():
    levels = A.ndvi_levels(cfg["levels"][1]) if cfg["levels"][0] == "ndvi" else LEVELS[cfg["levels"][1]]
    asp = aspects_for(cfg["contrast"])
    for lat, idx in product(cfg["lats"], cfg["idx"]):
        combos = list(product([cfg["central"]] + [d for d in cfg["dates"] if d != cfg["central"]], TIME_VARIANTS, SLOPES))
        for dateset, tv, slope in tqdm(combos, desc=f"{study} {idx} {lat}"):
            runs = make_runs(study, lat, dateset, tv)
            years = np.array([r[0] for r in runs])
            zen = np.array([c[0] for r in runs for c in r[1]])
            azi = np.array([c[1] for r in runs for c in r[1]])
            asp_all = np.concatenate(list(asp.values()))
            cosi_min = float(G.cos_incidence(zen[:, None], azi[:, None], slope, asp_all[None, :]).min())
            for tile, code in A.curve_candidates(models, cfg["cover"], slope):
                ok = A.qualifies(models[tile], code, A.INDEX_BANDS[idx], zen)
                rec = {"study": study, "lat": lat, "index": idx, "dates": dateset, "time": tv, "slope": slope,
                       "tile": tile, "code": code, "qualifies": ok, "zen_min": zen.min(), "zen_max": zen.max(), "cosi_min": cosi_min}
                if ok:
                    art = A.run_artefact(runs, asp, slope, levels, idx, models[tile], code)
                    tr = {k: A.trend_per_decade(years, v) * (1 if idx == "tca" else 1e3) for k, v in art.items()}
                    rec.update({f"trend {k}": v for k, v in tr.items()})
                    names = list(asp)
                    rec["contrast"] = tr[names[0]] - tr[names[1]]
                    flat = float(A.index(idx, {b: np.asarray(levels[b]) for b in A.INDEX_BANDS[idx]}))
                    rec["flat"] = flat
                records.append(rec)
res = pd.DataFrame(records)
res.to_csv(OUT / "per_curve_runs.csv", index=False)
print(len(res), "curve runs;", int(res.qualifies.sum()), "qualifying")

def summarise(g, cfg, quantity):
    cen = g[(g.dates == cfg["central"]) & (g.time == "base") & (g.slope == cfg["slope"]) & g.qualifies]
    allq = g[g.qualifies]
    # a run set counts only with at least 2 qualifying curves
    nq = allq.groupby(["dates", "time", "slope"]).size()
    keep = nq[nq >= 2].index
    allq = allq.set_index(["dates", "time", "slope"]).loc[lambda d: d.index.isin(keep)].reset_index()
    lit = allq[allq.cosi_min >= 0.1]
    return {"n curves central": len(cen), "central": float(cen[quantity].median()) if len(cen) >= 2 else np.nan,
            "lo": float(allq[quantity].min()) if len(allq) else np.nan,
            "hi": float(allq[quantity].max()) if len(allq) else np.nan,
            "lo (cos i >= 0.1)": float(lit[quantity].min()) if len(lit) else np.nan,
            "hi (cos i >= 0.1)": float(lit[quantity].max()) if len(lit) else np.nan,
            "run sets with cos i < 0.1": int((allq.drop_duplicates(["dates", "time", "slope"]).cosi_min < 0.1).sum()),
            "flat": float(cen["flat"].median()) if len(cen) else np.nan,
            "central tiles": ", ".join(sorted({f"{t}:{c}" for t, c in zip(cen.tile, cen.code)})),
            "zenith range (central)": f"{cen.zen_min.min():.1f}-{cen.zen_max.max():.1f}" if len(cen) else ""}


summ = []
for (study, lat, idx), g in res.groupby(["study", "lat", "index"], sort=False):
    cfg = STUDIES[study]
    quants = ["contrast"] if cfg["contrast"] != "single" else ["trend W", "trend E", "contrast"]
    for q in quants:
        s = summarise(g, cfg, q)
        label = {"contrast": {"NE-NW": "NE - NW", "P-E": "polar - equatorial", "single": "W - E"}[cfg["contrast"]],
                 "trend W": "W slope", "trend E": "E slope"}[q]
        summ.append({"study": study, "lat": lat, "index": idx, "quantity": label, **s})
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "summary_by_study.csv", index=False)
with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 60):
    display(summ.round(3))
qual = res.groupby(["study", "lat", "index", "dates", "time"]).qualifies.agg(["sum", "size"]).reset_index()
qual.to_csv(OUT / "qualifying_curves.csv", index=False)

# ## 5 Verdicts (rule of the audit plan) and context

def verdict(central, lo, hi, reported):
    if reported is None or not np.isfinite(central):
        return None
    if central / reported >= 0.25 and lo * hi > 0 and np.sign(lo) == np.sign(reported):
        return "At risk"
    if max(abs(lo), abs(hi)) < 0.10 * abs(reported):
        return "Safe"
    return "Uncertain"


reg = pd.read_csv(REGISTER).set_index("key")["value"]
rows = []
# xie: notebook 35 numbers, not recomputed
for sc in ("A", "B"):
    c, lo, hi = reg[f"xie_viab_central_{sc}_we"], reg[f"xie_viab_grid_{sc}_we_min"], reg[f"xie_viab_grid_{sc}_we_max"]
    rows.append({"study": "xie", "lat": 33.0, "index": "ndvi", "quantity": f"W - E (scenario {sc})", "reported": 5.0,
                 "central": c, "lo": lo, "hi": hi, "share (%)": c / 5.0 * 100, "verdict": verdict(c, lo, hi, 5.0),
                 "reason": "notebook 35; sign not settled", "context": ""})
REPORTED = {"bayle25": 31.0}
CONTEXT = {"chipman": ("regional NDVImax change 0.018 over 1984-2024 = 4.5 per decade", 4.5),
           "zou": ("global mean greening 0.0024 per year = 24 per decade", 24.0)}
REASON = {"chipman": "no magnitude in comparable units (frequency of significant cells)",
          "zou": "no magnitude in comparable units (share of cells)",
          "baglioni": "no magnitude (Mann-Kendall tau and significance only)",
          "macek": "no magnitude (standardised coefficient)",
          "fan": "reported effect is a planted-natural pair contrast; aspect composition of the pairs not given"}
for _, r in summ.iterrows():
    rep = REPORTED.get(r.study) if r.quantity in ("W slope", "E slope") else None
    v = verdict(r.central, r.lo, r.hi, rep) if rep else None
    if not np.isfinite(r.central):
        v, reason = "Uncertain", f"not assessable ({int(r['n curves central'])} qualifying curves at the central conditions)"
    elif v is None:
        v, reason = "Uncertain", REASON.get(r.study, "")
    else:
        reason = "rule of the audit plan"
    ctx = ""
    if r.study in CONTEXT and np.isfinite(r.central):
        ctx = f"{r.central / CONTEXT[r.study][1] * 100:+.0f} % of the {CONTEXT[r.study][0]}"
    elif np.isfinite(r.central) and np.isfinite(r.flat) and r["index"] != "tca":
        ctx = f"{r.central / 1e3 / r.flat * 100:+.2f} % of the flat {r['index']} ({r.flat:.3f}) per decade"
    rows.append({"study": r.study, "lat": r.lat, "index": r["index"], "quantity": r.quantity, "reported": rep,
                 "central": r.central, "lo": r.lo, "hi": r.hi, "lo (cos i >= 0.1)": r["lo (cos i >= 0.1)"],
                 "hi (cos i >= 0.1)": r["hi (cos i >= 0.1)"],
                 "share (%)": r.central / rep * 100 if rep else np.nan, "verdict": v, "reason": reason, "context": ctx})
tab = pd.DataFrame(rows)
# study verdict for single-aspect studies with a magnitude: At risk if either aspect is, Safe if both are
for study in REPORTED:
    vs = tab[(tab.study == study) & tab.quantity.isin(["W slope", "E slope"])].verdict.tolist()
    sv = "At risk" if "At risk" in vs else ("Safe" if vs and all(x == "Safe" for x in vs) else "Uncertain")
    tab.loc[tab.study == study, "study verdict"] = sv
for study in tab.study.unique():
    if study not in REPORTED:
        vs = set(tab.loc[tab.study == study, "verdict"])
        tab.loc[tab.study == study, "study verdict"] = "Safe" if vs == {"Safe"} else "Uncertain"
tab.to_csv(OUT / "results.csv", index=False)
with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 80):
    display(tab.round(3))

for _, r in tab[tab.study != "xie"].iterrows():
    key = f"{r.study}_{r['index']}_{int(round(r.lat))}n_{r.quantity.replace(' - ', '_minus_').replace(' ', '_').lower()}"
    unit = "deg per decade" if r["index"] == "tca" else "1e-3 index per decade"
    put(f"{key}_central", r.central, unit, f"median over qualifying curves at the central conditions; verdict "
        f"{r.verdict}", SRC + "results.csv", lo=r.lo, hi=r.hi)
for study, sv in tab.groupby("study")["study verdict"].first().items():
    print(f"{study}: {sv}")

# ## 6 Diagnostic outside the audit plan: slope, period and season (Landsat 5 only, Centovalli)
#
# Added to explain why the audit's forest values are smaller than Table 3 (Landsat 5,
# real points with median slopes about 33 deg). Centovalli forest curves (density classes 10-13), 46 N, Landsat 5 only
# 1990-2011, flat Centovalli forest levels; W - E trend, median over the four curves (all and qualifying under the c
# rule). Not a verdict; labelled sensitivity.

slope_pts = []
for tile in TILES:
    pts = P.load(TP, tile)["pts"]
    s_, a_ = np.asarray(pts["slope"]), np.asarray(pts["aspect"])
    sf_ = np.asarray(P.stable_forest(pts)) & (s_ >= 10)
    slope_pts.append({"tile": tile, "median slope W": float(np.median(s_[sf_ & (a_ >= 225) & (a_ < 315)])),
                      "median slope E": float(np.median(s_[sf_ & (a_ >= 45) & (a_ < 135)]))})
slope_pts = pd.DataFrame(slope_pts).set_index("tile")
slope_pts.to_csv(OUT / "diag_table3_point_slopes.csv")
display(slope_pts.round(1))

lat_d = 46.0
l5_d = A.l5_times(X.inventory_plateau(inv, cen, lon_range=(6, 14), lat_range=(lat_d - 3, lat_d + 3)), lat_d,
                  range(1990, 2012))
m_d = models["centovalli"]
lev_d = LEVELS[("centovalli", "forest")]
DSETS = {"1 Aug": [(8, 1)], "Jun-Sep": [(mo, 15) for mo in (6, 7, 8, 9)], "Mar-Nov": [(mo, 15) for mo in range(3, 12)]}
drows = []
for dname, dates in tqdm(DSETS.items(), desc="diagnostic"):
    runs_d = [(y, [X.sun(lat_d, 0.0, y, mo, dd, float(l5_d[y])) for (mo, dd) in dates]) for y in range(1990, 2012)]
    zen_d = np.array([c[0] for r in runs_d for c in r[1]])
    for slope in (20.0, 34.0):
        cls = 1 if slope <= 25 else 2
        for idx in ("ndvi", "evi"):
            vals = []
            for dens in (10, 11, 12, 13):
                code = dens * 10 + cls
                if code not in m_d.codes:
                    continue
                art = A.run_artefact(runs_d, asp_we, slope, lev_d, idx, m_d, code)
                yrs = [r[0] for r in runs_d]
                we = (A.trend_per_decade(yrs, art["W"]) - A.trend_per_decade(yrs, art["E"])) * 1e3
                vals.append((we, A.qualifies(m_d, code, A.INDEX_BANDS[idx], zen_d)))
            q = [v for v, ok in vals if ok]
            drows.append({"dates": dname, "slope": slope, "index": idx,
                          "W - E all curves": float(np.median([v for v, _ in vals])),
                          "W - E qualifying": float(np.median(q)) if q else np.nan,
                          "n curves": len(vals), "n qualifying": len(q),
                          "zenith range": f"{zen_d.min():.1f}-{zen_d.max():.1f}"})
diag = pd.DataFrame(drows)
diag.to_csv(OUT / "diag_slope_period_season.csv", index=False)
display(diag.round(2))
for _, r in diag.iterrows():
    key = f"diag_{r['index']}_{r.dates.replace(' ', '').replace('-', '_').lower()}_{int(r.slope)}deg_we"
    put(key, r["W - E all curves"], "1e-3 index per decade",
        f"diagnostic outside the audit plan: Centovalli forest curves, 46 N, Landsat 5 only 1990-2011, {r.dates}, median of "
        f"{int(r['n curves'])} curves ({int(r['n qualifying'])} qualifying)", SRC + "diag_slope_period_season.csv",
        n=int(r["n curves"]))
for tile, r in slope_pts.iterrows():
    put(f"diag_slope_w_{tile}", r["median slope W"], "deg", "median slope of Table 3 west forest points (slope >= 10)",
        SRC + "diag_table3_point_slopes.csv")
    put(f"diag_slope_e_{tile}", r["median slope E"], "deg", "median slope of Table 3 east forest points (slope >= 10)",
        SRC + "diag_table3_point_slopes.csv")

# ## 7 Numbers cited in the manuscript Discussion (registered for traceability)
#
# Shares derived from section 5, the Landsat 5-only Xie value of notebook 35, and the Table 3 rows for Landsat 5 EVI at
# Centovalli (from `tables/paper/table3_west_minus_east.csv`, not recomputed).

t3all = pd.read_csv(ROOT / "analyses" / "method-paper" / "tables" / "paper" / "table3_west_minus_east.csv")
for kind, tag in (("raw", "raw"), ("scsc-stack", "scsc_stack"), ("predicted artefact", "predicted")):
    v = t3all[(t3all.tile == "centovalli") & (t3all.sensor_period == "L5") & (t3all["index"] == "evi")
              & (t3all.kind == kind)].iloc[0]
    put(f"t3_centovalli_evi_l5_{tag}", v.w_minus_e_1e3_per_decade, "1e-3 EVI per decade",
        f"Table 3, Landsat 5, Centovalli, EVI, W - E, {kind}", "analyses/method-paper/tables/paper/table3_west_minus_east.csv",
        lo=v.ci_low, hi=v.ci_high)
    print(kind, round(float(v.w_minus_e_1e3_per_decade), 2))
fan_rows = tab[(tab.study == "fan") & tab.quantity.isin(["W slope", "E slope"])]
for _, r in fan_rows.iterrows():
    pct = r.central / 1e3 / float(summ[(summ.study == "fan") & (summ.quantity == r.quantity)].flat.iloc[0]) * 100
    put(f"fan_evi2_{r.quantity.split()[0].lower()}_pct_per_decade", pct, "% of the flat EVI2 per decade",
        "central EVI2 artefact / flat Ghandruk forest EVI2; compare Fan et al. 3.28 % per decade", SRC + "results.csv")
    print("fan", r.quantity, round(pct, 2))
for _, r in tab[(tab.study == "bayle25") & tab.quantity.isin(["W slope", "E slope"])].iterrows():
    put(f"bayle25_kndvi_{r.quantity.split()[0].lower()}_share_pct", r["share (%)"], "% of 0.0031 per year",
        "central kNDVI artefact / Bayle et al. forest-expansion trend", SRC + "results.csv")
    print("bayle25", r.quantity, round(r["share (%)"], 2))
l5x = float(reg44["xie_viab_l5only_we"])
put("xie_l5only_share_pct", l5x / 5.0 * 100, "% of +5.0e-3 per decade",
    "notebook 35 Landsat 5-only W - E (xie_viab_l5only_we) / Xie et al. W - E", "logs/results_register.csv")
print("xie Landsat 5 only share", round(l5x / 5.0 * 100, 2))

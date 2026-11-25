"""Parse a tile's point tables and fit its stack models and spatial blocks (NumPy; no Earth Engine).

    python local_models.py <tile> tm      Landsat 5/7 (the paper)
    python local_models.py <tile> oli     Landsat 8-9

Inputs, in Datasets/03_analysis_ready/tile_points/<tile>/ unless POINT_TABLES_DIR is set (written by point_tables.py):
lookup_<family>.json, tile.json, <tile>_v2_static_points.csv and the image tables exports/<tile>_v2_<family>_<year>.csv.
What it produces in the same folder:
- table_<family>.npz: the image tables as arrays (images x points; reflectance, flags); reused when the exports are
  absent or older;
- model_density_<family>.json: the stack model (worldcover-density strata), used for the correction and diagnose();
- results_<family>.json: masked shares, variogram ranges and the block size of the spatial cross-validation, and
  cross-validated correction measures.
Used by: drift_correction.py and drift_matched.py, and the tile analyses in notebooks 01, 02, 04, 14-16, 18 and 20-31
(Figs. 3-6, Tables 3-5; the block size also sets the bootstrap blocks of Fig. 4 and Table 3).

The tables of the paper were made on 2026-11-12 with topocorr at commit f4eede5, whose fitting code is the same as in
topocorr 0.1.0.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from topocorr import _reference as ref
from topocorr.flags import EXCLUDED
from topocorr.model import DENSITY_NAMES, WORLDCOVER_CLASSES
from topocorr.stack import StackModel

ROOT = Path(__file__).resolve().parents[2]
POINTS = Path(os.environ.get("POINT_TABLES_DIR", ROOT / "Datasets" / "03_analysis_ready" / "tile_points"))
BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
SCALE, OFFSET = 2.75e-5, -0.2
MIN_PIXELS = 100
VERSION = "v2"
FOLDS = 5


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---- loading ----------------------------------------------------------------------------------------


def load(tile, family="oli"):
    d_dir = POINTS / tile
    lookup = json.loads((d_dir / f"lookup_{family}.json").read_text(encoding="utf-8"))
    exports = d_dir / "exports"
    static_file = d_dir / f"{tile}_{VERSION}_static_points.csv"
    if not static_file.exists():
        static_file = exports / static_file.name
    static = list(csv.DictReader(static_file.open(encoding="utf-8")))
    static.sort(key=lambda r: int(float(r["pid"])))
    pts = {k: np.array([float(r[k]) for r in static]) for k in
           ("pid", "lon", "lat", "stratum", "slope", "aspect", "elevation", "treecover2000", "loss",
            "worldcover")}  # fmt: skip
    n_t, n_p = len(lookup["images"]), len(static)
    pid_index = {int(p): k for k, p in enumerate(pts["pid"])}
    cached = d_dir / f"table_{family}.npz"
    files = sorted(exports.glob(f"{tile}_{VERSION}_{family}_*.csv"))
    if cached.exists() and (not files or cached.stat().st_mtime > max(f.stat().st_mtime for f in files)):
        arrays = dict(np.load(cached))
    else:
        arrays = {b: np.full((n_t, n_p), np.nan) for b in BANDS}
        arrays["flag"] = np.full((n_t, n_p), -1.0)
        for f in files:
            for r in csv.DictReader(f.open(encoding="utf-8")):
                t, k = int(float(r["t"])), pid_index[int(float(r["pid"]))]
                arrays["flag"][t, k] = float(r["tc_flag"]) if r["tc_flag"] != "" else -1
                for b in BANDS:
                    if r[b] != "":
                        arrays[b][t, k] = float(r[b]) * SCALE + OFFSET
            log(f"parsed {f.name}")
        np.savez_compressed(cached, **arrays)
    images = lookup["images"]
    zen = np.array([im["zenith"] for im in images])
    azi = np.array([im["azimuth"] for im in images])
    ci = np.cos(np.radians(zen))[:, None] * np.cos(np.radians(pts["slope"]))[None, :] + (
        np.sin(np.radians(zen))[:, None] * np.sin(np.radians(pts["slope"]))[None, :]
        * np.cos(np.radians(azi[:, None] - pts["aspect"][None, :]))
    )  # fmt: skip
    flag = arrays["flag"].astype(int)
    present = flag >= 0
    usable = present & ((np.where(present, flag, 0) & EXCLUDED) == 0) & np.isfinite(arrays["nir"])
    tile_info = json.loads((d_dir / "tile.json").read_text(encoding="utf-8"))
    return {"tile": tile, "family": family, "shadow_search": int(tile_info["shadow_search"]),
            "images": images,
            "zen": zen, "azi": azi, "pts": pts, "ci": ci,
            "data": {b: arrays[b] for b in BANDS}, "present": present, "usable": usable,
            "time": np.array([im["time"] for im in images], dtype=float)}  # fmt: skip


# ---- spatial structure: variogram and blocks -------------------------------------------------------


def utm_xy(pts):
    lat0 = np.radians(np.mean(pts["lat"]))
    x = (pts["lon"] - pts["lon"].mean()) * 111320 * np.cos(lat0)
    y = (pts["lat"] - pts["lat"].mean()) * 110950
    return x, y


def variogram_range(x, y, values, max_lag=12000, n_bins=24, max_pairs=400000, seed=0):
    """Practical range (m) of an exponential model fitted to the binned empirical semivariogram."""
    rng = np.random.default_rng(seed)
    n = x.size
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    h = np.hypot(x[i] - x[j], y[i] - y[j])
    g = 0.5 * (values[i] - values[j]) ** 2
    bins = np.linspace(0, max_lag, n_bins + 1)
    mid = 0.5 * (bins[1:] + bins[:-1])
    gamma = np.array([g[(h >= a) & (h < b)].mean() if ((h >= a) & (h < b)).any() else np.nan
                      for a, b in zip(bins[:-1], bins[1:], strict=True)])  # fmt: skip
    ok = np.isfinite(gamma)
    best = (np.inf, np.nan, np.nan, np.nan)
    for a in np.linspace(200, max_lag, 120):  # practical range 3a of exp(-h/a)
        shape = 1 - np.exp(-3 * mid[ok] / a)
        design = np.column_stack([np.ones(ok.sum()), shape])
        coef, res, *_ = np.linalg.lstsq(design, gamma[ok], rcond=None)
        sse = float(np.sum((design @ coef - gamma[ok]) ** 2))
        if sse < best[0] and coef[1] > 0:
            best = (sse, a, coef[0], coef[1])
    if not np.isfinite(best[1]):  # no spatial structure within max_lag: pure nugget
        best = (np.inf, 0.0, float(np.nanmean(gamma)), 0.0)
    return {"range_m": float(best[1]), "nugget": float(best[2]), "partial_sill": float(best[3]),
            "lags_m": mid[ok].tolist(), "gamma": gamma[ok].tolist()}  # fmt: skip


def blocks(x, y, size, folds=FOLDS, seed=0):
    """Fold of each point: square blocks of ``size`` metres, assigned to folds at random."""
    bx = np.floor((x - x.min()) / size).astype(int)
    by = np.floor((y - y.min()) / size).astype(int)
    block = bx * 1000 + by
    ids = np.unique(block)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ids, rng.permutation(np.arange(ids.size) % folds), strict=True))
    return np.array([fold_of[b] for b in block]), ids.size


# ---- models and corrections ------------------------------------------------------------------------


def model_from_points(d, fit_points, min_pixels=MIN_PIXELS):
    codes_all = d["pts"]["stratum"].astype(int)
    fit_ok = fit_points & (codes_all != 9) & (d["pts"]["loss"] == 0)
    codes = sorted({int(c) for c in codes_all[fit_ok]})
    s = np.zeros((len(d["images"]), len(codes), len(BANDS), 6))
    for t in range(len(d["images"])):
        u = d["usable"][t] & fit_ok
        x_all = d["ci"][t]
        for j, code in enumerate(codes):
            use = u & (codes_all == code)
            if use.sum() < 3:
                continue
            for b, band in enumerate(BANDS):
                ok = use & np.isfinite(d["data"][band][t])
                x, y = x_all[ok], d["data"][band][t, ok]
                s[t, j, b] = [x.size, x.sum(), (x * x).sum(), y.sum(), (x * y).sum(), (y * y).sum()]
    names = {str(k): v for k, v in WORLDCOVER_CLASSES.items()}
    names.update({str(k): v for k, v in DENSITY_NAMES.items()})
    images = [{"id": im["index"], "time": float(im["time"]), "zenith": float(im["zenith"]),
               "azimuth": float(im["azimuth"]), "sensor": im["sensor"]} for im in d["images"]]  # fmt: skip
    settings = {"strata": "worldcover-density", "cover_names": names,
                "slope_classes": [5.0, 25.0, 40.0, 60.0], "degree": 2, "samples_per_stratum": 500,
                "min_pixels": min_pixels, "min_images": 10, "steep": 60.0, "dem": "glo30",
                "shadow_search": d["shadow_search"],
                "seed": 42, "sensor_family": "OLI" if d["family"] == "oli" else "TM/ETM+"}  # fmt: skip
    return StackModel.build(BANDS, codes, images, s, settings)


def correct(d, model, fit_points, method, need):
    """Corrected bands (all points) and the corrected mask, for 'none', 'scsc-image', 'scsc-stack',
    'se-stack'; fits use only ``fit_points``."""
    codes = d["pts"]["stratum"].astype(int)
    cos_s = np.cos(np.radians(d["pts"]["slope"]))
    trees = np.isin(codes // 10, (10, 11, 12, 13))
    out = {b: d["data"][b].copy() for b in BANDS}
    done = {b: np.zeros(d["ci"].shape, bool) for b in BANDS}
    if method == "none":
        return out, done
    for t in range(len(d["images"])):
        z = d["zen"][t]
        cz = np.cos(np.radians(z))
        x = d["ci"][t]
        u = d["usable"][t]
        for band in BANDS:
            y = d["data"][band][t]
            fin = u & np.isfinite(y)
            if method == "scsc-image":
                f = ref.fit_c(y[fin & trees & fit_points], x[fin & trees & fit_points])
                if f.usable(need):
                    out[band][t, fin] = (y * (cos_s * cz + f.c) / (x + f.c))[fin]
                    done[band][t] = fin
            elif method == "scsc-stack":
                c = np.full(y.shape, np.nan)
                for code in model.codes:
                    cv = model.curve(band, code)
                    if cv is not None:
                        c[codes == code] = cv(z)
                ok = fin & np.isfinite(c) & (c >= 0)
                out[band][t, ok] = (y * (cos_s * cz + c) / (x + c))[ok]
                done[band][t] = ok
            elif method == "se-stack":
                for code in model.codes:
                    sel = fin & (codes == code)
                    use = sel & fit_points
                    if use.sum() < need:
                        continue
                    f = ref.fit_c(y[use], x[use])
                    if f.m > 0:
                        out[band][t, sel] = (y - f.m * (x - cz))[sel]
                        done[band][t] |= sel
    return out, done


def measures(d, out, done, eval_points):
    month = np.array([time.gmtime(t / 1000).tm_mon for t in d["time"]])
    year = d["time"] / 1000 / 86400 / 365.25 + 1970
    north_hemisphere = np.mean(d["pts"]["lat"]) >= 0
    winter = np.isin(month, [11, 12, 1, 2] if north_hemisphere else [5, 6, 7, 8])
    summer = np.isin(month, [5, 6, 7, 8] if north_hemisphere else [11, 12, 1, 2])
    a = d["pts"]["aspect"]
    poleward = (a >= 315) | (a < 45) if north_hemisphere else (a >= 135) & (a < 225)
    equatorward = (a >= 135) & (a < 225) if north_hemisphere else (a >= 315) | (a < 45)
    design = ref.harmonic_design(year, 2)
    design = np.column_stack([design, year - year.mean()])
    res = {}
    nir = out["nir"]
    r_vals = {}
    for name, sel in (("all", np.ones(month.size, bool)), ("summer", summer), ("winter", winter)):
        rs = []
        for t in np.flatnonzero(sel):
            use = d["usable"][t] & eval_points & np.isfinite(nir[t])
            if use.sum() >= 100:
                rs.append(np.corrcoef(d["ci"][t, use], nir[t, use])[0, 1])
        r_vals[name] = float(np.median(rs)) if rs else None
    res["r_nir_cos_i"] = r_vals
    y = np.where(d["usable"], nir, np.nan)
    res["winter_gap_equatorward_minus_poleward"] = float(
        np.nanmean(y[winter][:, eval_points & equatorward]) - np.nanmean(y[winter][:, eval_points & poleward])
    )  # fmt: skip
    sds = []
    for k in np.flatnonzero(eval_points):
        use = d["usable"][:, k] & np.isfinite(nir[:, k])
        if use.sum() < 40:
            continue
        beta, *_ = np.linalg.lstsq(design[use], nir[use, k], rcond=None)
        sds.append((nir[use, k] - design[use] @ beta).std(ddof=design.shape[1]))
    res["temporal_sd_nir"] = float(np.median(sds)) if sds else None
    res["temporal_sd_nir_points"] = len(sds)
    # NDVI only where nir and red were corrected together (or both left raw), as topocorr requires
    # Only physically valid pairs (NIR and red > 0): Collection 2 has slightly negative red in dark
    # shaded forest, where NDVI is meaningless.
    together = (done["nir"] == done["red"]) & (nir > 0) & (out["red"] > 0)
    ndvi = np.where(together, (nir - out["red"]) / (nir + out["red"]), np.nan)
    sds, mads = [], []
    for k in np.flatnonzero(eval_points):
        use = d["usable"][:, k] & np.isfinite(ndvi[:, k])
        if use.sum() < 40:
            continue
        beta, *_ = np.linalg.lstsq(design[use], ndvi[use, k], rcond=None)
        e = ndvi[use, k] - design[use] @ beta
        sds.append(e.std(ddof=design.shape[1]))
        mads.append(1.4826 * np.median(np.abs(e - np.median(e))))
    res["temporal_sd_ndvi"] = float(np.median(sds)) if sds else None
    res["temporal_mad_ndvi"] = float(np.median(mads)) if mads else None
    res["temporal_sd_ndvi_points"] = len(sds)
    obs = d["usable"] & eval_points[None, :]
    res["ndvi_mixed_share"] = float((done["nir"] != done["red"])[obs].mean())
    pushed = np.zeros(obs.shape, bool)  # >= 0 before correction, < 0 after (any band)
    raw_negative = np.zeros(obs.shape, bool)  # already < 0 in Collection 2 (any band)
    for band in BANDS:
        raw = d["data"][band]
        pushed |= np.isfinite(out[band]) & (out[band] < 0) & (raw >= 0)
        raw_negative |= np.isfinite(raw) & (raw < 0)
    res["below_zero_share"] = float(pushed[obs].mean())
    res["raw_negative_share"] = float(raw_negative[obs].mean())
    res["corrected_share"] = {b: float(done[b][obs].mean()) for b in ("nir", "red", "swir1")}
    return res


def main(tile, family="oli"):
    d = load(tile, family)
    pts = d["pts"]
    n_p = pts["pid"].size
    log(f"{tile}: {len(d['images'])} images x {n_p} points")
    masked = 1 - d["present"].sum(axis=1) / n_p
    flagged = 1 - d["usable"].sum(axis=1) / n_p
    x, y = utm_xy(pts)
    forest = np.isin(pts["stratum"].astype(int) // 10, (10, 11, 12, 13)) & (pts["loss"] == 0)
    vg = {k: variogram_range(x, y, pts[k]) for k in ("treecover2000", "slope")}
    size = max(5000.0, max(v["range_m"] for v in vg.values()))
    fold, n_blocks = blocks(x, y, size)
    log(f"{tile}: block size {size:.0f} m, {n_blocks} blocks")

    full_model = model_from_points(d, np.ones(n_p, bool))
    full_model.to_json(POINTS / tile / f"model_density_{family}.json")
    log(f"{tile}: model {full_model.id} saved")

    methods = ("none", "scsc-image", "scsc-stack", "se-stack")
    per_fold = {m: [] for m in methods}
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        model = model_from_points(d, train, MIN_PIXELS // 2)
        for m in methods:
            out, done = correct(d, model, train, m, MIN_PIXELS // 2)
            per_fold[m].append(measures(d, out, done, test & forest))
        log(f"{tile}: fold {k + 1}/{FOLDS} done")

    def summarise(rows):
        keys = ["winter_gap_equatorward_minus_poleward", "temporal_sd_nir", "temporal_sd_ndvi",
                "temporal_mad_ndvi", "temporal_sd_nir_points", "temporal_sd_ndvi_points",
                "ndvi_mixed_share",
                "below_zero_share", "raw_negative_share"]  # fmt: skip
        s = {}
        for k in keys:  # folds without enough held-out observations give None and are skipped
            v = [r[k] for r in rows if r[k] is not None]
            s[k] = [float(np.mean(v)), float(np.std(v)), len(v)] if v else None
        for season in ("all", "summer", "winter"):
            v = [r["r_nir_cos_i"][season] for r in rows if r["r_nir_cos_i"][season] is not None]
            s[f"r_nir_cos_i_{season}"] = [float(np.mean(v)), float(np.std(v))] if v else None
        for b in ("nir", "red", "swir1"):
            s[f"corrected_{b}"] = [np.mean([r["corrected_share"][b] for r in rows])]
        return s

    results = {
        "tile": tile, "images": len(d["images"]), "points": int(n_p),
        "forest_points": int(forest.sum()), "flat_points": int((pts["stratum"] == 9).sum()),
        "masked_share": {"mean": float(masked.mean()), "median": float(np.median(masked))},
        "unusable_share_incl_shadow": float(flagged.mean()),
        "variogram": {k: {kk: vv for kk, vv in v.items() if kk in ("range_m", "nugget", "partial_sill")}
                      for k, v in vg.items()},
        "block_size_m": size, "blocks": int(n_blocks),
        "cross_validation": {m: summarise(rows) for m, rows in per_fold.items()},
        "model_id": full_model.id,
    }  # fmt: skip
    (POINTS / tile / f"results_{family}.json").write_text(json.dumps(results, indent=1, default=float),
                                                          encoding="utf-8")  # fmt: skip
    log(f"{tile}: results saved")


if __name__ == "__main__":
    main(*sys.argv[1:])

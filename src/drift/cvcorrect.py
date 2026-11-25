"""Cross-validated terrain correction of the tile point tables and west-minus-east statistics.

The stack model of each fold is fitted on the points of the other folds (square blocks of the tile's block size,
assigned to five folds at random), and the corrected reflectance of a point always comes from a model that did
not see it. Methods: ``scsc-stack`` (SCS+C with c from topocorr's stack curve c(theta_z) per stratum and band) and
``scsc-image`` (SCS+C with c fitted per image on the training forest points; images whose fit fails are dropped).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from topocorr import _reference as ref
from topocorr.model import DENSITY_NAMES, WORLDCOVER_CLASSES
from topocorr.stack import StackModel

from . import points as P

BANDS = P.BANDS
CORRECTED = ("nir", "red", "blue")
FOLDS = 5
MIN_PIXELS = 100
MIN_OBS = 20
MIN_SLOPE = 10.0
NEEDS = {"ndvi": ("nir", "red"), "nir": ("nir",), "red": ("red",), "nirv": ("nir", "red"), "evi": ("nir", "red", "blue")}


# ---- loading and blocks -------------------------------------------------------------------------------------


def load(folder: Path, tile: str) -> dict:
    """Tile tables as :func:`drift.points.load`, plus cos i, block size and the settings the models need."""
    d = P.load(folder, tile)
    pts = d["pts"]
    zen, azi = d["zen"], d["azi"]
    s, a = np.radians(pts["slope"]), np.radians(pts["aspect"])
    z = np.radians(zen)[:, None]
    d["ci"] = np.cos(z) * np.cos(s)[None, :] + np.sin(z) * np.sin(s)[None, :] * np.cos(np.radians(azi)[:, None] - a[None, :])
    tdir = Path(folder) / tile
    d["shadow_search"] = int(json.loads((tdir / "tile.json").read_text(encoding="utf-8"))["shadow_search"])
    d["block_size_m"] = float(json.loads((tdir / "results_tm.json").read_text(encoding="utf-8"))["block_size_m"])
    d["full_model_path"] = tdir / "model_density_tm.json"
    x, y = utm_xy(pts)
    size = d["block_size_m"]
    d["fold"] = folds(x, y, size)
    d["block"] = np.floor((x - x.min()) / size).astype(int) * 1000 + np.floor((y - y.min()) / size).astype(int)
    codes = pts["stratum"].astype(int)
    forest = np.isin(codes // 10, P.FOREST_GROUPS) & (pts["loss"] == 0)
    steep = pts["slope"] >= MIN_SLOPE
    d["east"] = forest & steep & (pts["aspect"] >= 45) & (pts["aspect"] < 135)
    d["west"] = forest & steep & (pts["aspect"] >= 225) & (pts["aspect"] < 315)
    return d


def utm_xy(pts: dict) -> tuple[np.ndarray, np.ndarray]:
    lat0 = np.radians(np.mean(pts["lat"]))
    return (pts["lon"] - pts["lon"].mean()) * 111320 * np.cos(lat0), (pts["lat"] - pts["lat"].mean()) * 110950


def folds(x: np.ndarray, y: np.ndarray, size: float, n: int = FOLDS, seed: int = 0) -> np.ndarray:
    """Fold of each point: square blocks of ``size`` metres, assigned to folds at random."""
    block = np.floor((x - x.min()) / size).astype(int) * 1000 + np.floor((y - y.min()) / size).astype(int)
    ids = np.unique(block)
    fold_of = dict(zip(ids, np.random.default_rng(seed).permutation(np.arange(ids.size) % n), strict=True))
    return np.array([fold_of[b] for b in block])


# ---- models and corrections ---------------------------------------------------------------------------------


def model_from_points(d: dict, fit_points: np.ndarray, min_pixels: int = MIN_PIXELS, image_mask: np.ndarray | None = None,
                      **settings) -> StackModel:
    """Stack model (WorldCover-density strata, quadratic c(theta_z)) fitted on ``fit_points``; with ``image_mask`` only
    those images enter the fit (the others get no stage-1 sums and drop out)."""
    codes_all = d["pts"]["stratum"].astype(int)
    fit_ok = fit_points & (codes_all != 9) & (d["pts"]["loss"] == 0)
    codes = sorted({int(c) for c in codes_all[fit_ok]})
    s = np.zeros((len(d["images"]), len(codes), len(BANDS), 6))
    for t in range(len(d["images"])):
        if image_mask is not None and not image_mask[t]:
            continue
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
    base = {"strata": "worldcover-density", "cover_names": names, "slope_classes": [5.0, 25.0, 40.0, 60.0],
            "degree": 2, "samples_per_stratum": 500, "min_pixels": min_pixels, "min_images": 10, "steep": 60.0,
            "dem": "glo30", "shadow_search": d["shadow_search"], "seed": 42, "sensor_family": "TM/ETM+"}  # fmt: skip
    base.update(settings)
    return StackModel.build(BANDS, codes, images, s, base)


def correct(d: dict, model: StackModel | None, fit_points: np.ndarray, method: str, need: int) -> tuple[dict, dict]:
    """Corrected bands (all points) and the mask of corrected observations; fits use only ``fit_points``."""
    codes = d["pts"]["stratum"].astype(int)
    cos_s = np.cos(np.radians(d["pts"]["slope"]))
    trees = np.isin(codes // 10, P.FOREST_GROUPS)
    out = {b: d["data"][b].copy() for b in CORRECTED}
    done = {b: np.zeros(d["ci"].shape, bool) for b in CORRECTED}
    for t in range(len(d["images"])):
        cz = np.cos(np.radians(d["zen"][t]))
        x = d["ci"][t]
        for band in CORRECTED:
            y = d["data"][band][t]
            fin = d["usable"][t] & np.isfinite(y)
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
                        c[codes == code] = cv(d["zen"][t])
                ok = fin & np.isfinite(c) & (c >= 0)
                out[band][t, ok] = (y * (cos_s * cz + c) / (x + c))[ok]
                done[band][t] = ok
            else:
                raise ValueError(method)
    return out, done


def corrected_cv(d: dict, method: str, image_mask: np.ndarray | None = None, **settings) -> tuple[dict, dict]:
    """Bands corrected with models fitted on the other folds (stack models on ``image_mask`` images only, if given)."""
    out = {b: np.full(d["ci"].shape, np.nan) for b in CORRECTED}
    done = {b: np.zeros(d["ci"].shape, bool) for b in CORRECTED}
    for k in range(FOLDS):
        train, test = d["fold"] != k, d["fold"] == k
        model = model_from_points(d, train, MIN_PIXELS // 2, image_mask, **settings) if method == "scsc-stack" else None
        o, dn = correct(d, model, train, method, MIN_PIXELS // 2)
        for b in out:
            out[b][:, test] = o[b][:, test]
            done[b][:, test] = dn[b][:, test]
    return out, done


# ---- per-point trends ---------------------------------------------------------------------------------------


def value(var: str, b: dict) -> np.ndarray:
    if var in ("nir", "red"):
        return b[var]
    if var == "evi":
        return ref.index("evi", b)
    nd = (b["nir"] - b["red"]) / (b["nir"] + b["red"])
    return nd * b["nir"] if var == "nirv" else nd


def trend(years: np.ndarray, values: np.ndarray) -> float:
    return ref.theil_sen(years, ref.deseasonalise(years, values, 2))


def positive(src: dict, bands, k: int, done: dict | None = None) -> np.ndarray:
    m = np.ones(src[bands[0]].shape[0], bool)
    for b in bands:
        m &= src[b][:, k] > 0
        if done is not None:
            m &= done[b][:, k]
    return m


# ---- west-minus-east statistics -----------------------------------------------------------------------------


def _we(v: np.ndarray, w: np.ndarray, e: np.ndarray) -> float:
    return float(np.median(v[w]) - np.median(v[e]))


def boot_we(arrays: dict, d: dict, pairs: dict | None = None, boot: int = 1000, seed: int = 0,
            combos: dict | None = None, ratios: dict | None = None) -> dict:
    """W - E difference of median point trends for each array, with 95 % intervals from resampled blocks.

    All derived quantities use the same resamples (paired): ``pairs`` name -> (a, b) gives W-E(a) - W-E(b);
    ``combos`` name -> [(coefficient, array key), ...] gives a linear combination of W - E values; ``ratios``
    name -> (numerator, denominator), both names of pairs or combos, gives their ratio."""
    west, east, block = d["west"], d["east"], d["block"]
    combos = dict(combos or {})
    for p, (a, b) in (pairs or {}).items():
        combos[p] = [(1.0, a), (-1.0, b)]
    ratios = ratios or {}
    sel = {k: (west & np.isfinite(v), east & np.isfinite(v)) for k, v in arrays.items()}
    est = {k: _we(arrays[k], *sel[k]) if sel[k][0].sum() >= 10 and sel[k][1].sum() >= 10 else np.nan for k in arrays}
    for c, terms in combos.items():
        est[c] = sum(w * est[k] for w, k in terms)
    for r, (a, b) in ratios.items():
        est[r] = est[a] / est[b]
    ids = np.unique(block[west | east])
    members = {b: np.flatnonzero((block == b) & (west | east)) for b in ids}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in est}
    for _ in range(boot):
        pick = np.concatenate([members[b] for b in rng.choice(ids, ids.size)])
        one = {}
        for k, v in arrays.items():
            w, e = pick[sel[k][0][pick]], pick[sel[k][1][pick]]
            one[k] = np.median(v[w]) - np.median(v[e]) if w.size and e.size else np.nan
        for c, terms in combos.items():
            one[c] = sum(wt * one[k] for wt, k in terms)
        for r, (a, b) in ratios.items():
            one[r] = one[a] / one[b]
        for k in est:
            draws[k].append(one[k])
    out = {}
    for k in est:
        lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
        out[k] = {"w_minus_e": float(est[k]), "lo": float(lo), "hi": float(hi)}
        if k in arrays:
            out[k].update(n_west=int(sel[k][0].sum()), n_east=int(sel[k][1].sum()))
    return out

"""Additional checks of the method paper (notebooks 27-31): paired Landsat 5 minus Landsat 7 contrasts with
other block sizes, date-matched acquisitions, negative controls, the Asia cell table with the path/row behind each cell.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import cvcorrect as C

# ---- blocks and paired statistics -------------------------------------------------------------------------------


def blocks(lon: np.ndarray, lat: np.ndarray, size_m: float) -> np.ndarray:
    """Square block id of each point for a block size in metres (same construction as cvcorrect.load)."""
    lat0 = np.radians(np.mean(lat))
    x = (lon - lon.mean()) * 111320 * np.cos(lat0)
    y = (lat - lat.mean()) * 110950
    return np.floor((x - x.min()) / size_m).astype(int) * 1000 + np.floor((y - y.min()) / size_m).astype(int)


def boot(arrays: dict, west: np.ndarray, east: np.ndarray, block: np.ndarray, pairs: dict | None = None,
         seed: int = 0, n: int = 1000) -> dict:  # fmt: skip
    """W - E statistics (cvcorrect.boot_we) for given groups and blocks."""
    return C.boot_we(arrays, {"west": west, "east": east, "block": block}, pairs, boot=n, seed=seed)


def boot_level(a: np.ndarray, b: np.ndarray, sel: np.ndarray, block: np.ndarray, seed: int = 0, n: int = 1000) -> dict:
    """Median of a minus median of b over the points ``sel`` (both finite), with 95 % intervals from block resamples."""
    ok = sel & np.isfinite(a) & np.isfinite(b)
    est = float(np.median(a[ok]) - np.median(b[ok]))
    ids = np.unique(block[ok])
    members = {i: np.flatnonzero((block == i) & ok) for i in ids}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = np.concatenate([members[i] for i in rng.choice(ids, ids.size)])
        draws.append(np.median(a[pick]) - np.median(b[pick]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": est, "lo": float(lo), "hi": float(hi), "points": int(ok.sum()), "blocks": int(ids.size)}


# ---- matched acquisitions -----------------------------------------------------------------------------------------


def matched_pairs(d: dict, l5: np.ndarray, l7: np.ndarray, max_days: float = 16.0) -> pd.DataFrame:
    """One-to-one pairs of Landsat 5 and Landsat 7 images (same path/row: each tile is one WRS-2 path/row) whose dates
    differ by at most ``max_days``; closest pairs first."""
    t = d["time_ms"] / 86_400_000.0
    i5, i7 = np.flatnonzero(l5), np.flatnonzero(l7)
    dt = np.abs(t[i5][:, None] - t[i7][None, :])
    cand = np.argwhere(dt <= max_days)
    cand = cand[np.argsort(dt[cand[:, 0], cand[:, 1]], kind="stable")]
    used5, used7, rows = set(), set(), []
    for a, b in cand:
        if a in used5 or b in used7:
            continue
        used5.add(a)
        used7.add(b)
        rows.append({"i5": int(i5[a]), "i7": int(i7[b]), "days": float(dt[a, b])})
    return pd.DataFrame(rows, columns=["i5", "i7", "days"]).sort_values("i5").reset_index(drop=True)


def pair_masks(d: dict, pairs: pd.DataFrame, stack: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Per-point observation masks (image x point) for the two sensors: a pair counts for a point only where the point
    is usable with positive NIR and red, raw and stack-corrected, in both images of the pair."""
    raw, (sb, sd) = d["data"], stack
    n_img, n_pts = d["usable"].shape

    def ok(i):
        m = d["usable"][i].copy()
        for b in ("nir", "red"):
            m &= (raw[b][i] > 0) & (sb[b][i] > 0) & sd[b][i]
        return m

    m5, m7 = np.zeros((n_img, n_pts), bool), np.zeros((n_img, n_pts), bool)
    for r in pairs.itertuples():
        both = ok(r.i5) & ok(r.i7)
        m5[r.i5] = both
        m7[r.i7] = both
    return m5, m7


def month_matched(d: dict, l5: np.ndarray, l7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Images of both sensors restricted to the calendar year-months in which both sensors have at least one image."""
    ym = np.floor(d["years"]).astype(int) * 100 + np.array(
        [np.datetime64(int(x), "ms").astype("datetime64[M]").astype(int) % 12 + 1 for x in d["time_ms"]])
    common = np.intersect1d(ym[l5], ym[l7])
    keep = np.isin(ym, common)
    return l5 & keep, l7 & keep


# ---- Asia cells ---------------------------------------------------------------------------------------------------

W, S, E, N = 25, -11, 105, 45
RES = 1 / 120
R_KM = 6371.0088
BOXES = {"asia_hkh": [[60, 21, 105, 40]],
         "asia_west_south": [[45, -11, 60, 40], [60, -11, 105, 21], [25, 30, 45, 45]]}  # as in notebooks 07 and 14


def merge_asia(maps: Path, merged: Path, source: Path) -> list[str]:
    """Merge the batch exports into one 1 km mosaic (notebook 14, cell 3) if it does not exist; returns band names."""
    import rasterio
    from rasterio.transform import from_origin

    files = []
    for batch, boxes in BOXES.items():
        for f in sorted((maps / batch).glob("*.tif")):
            k = int(re.match(rf"drift_global_{batch}_(\d+)", f.name).group(1))
            files.append((batch, boxes[k], f))
    with rasterio.open(files[0][2]) as s:
        bands = list(s.descriptions)
    if merged.exists() and source.exists():
        return bands
    width, height = round((E - W) / RES), round((N - S) / RES)
    profile = {"driver": "GTiff", "width": width, "height": height, "count": len(bands), "dtype": "float32",
               "crs": "EPSG:4326", "transform": from_origin(W, N, RES, RES), "nodata": np.nan, "tiled": True,
               "blockxsize": 512, "blockysize": 512, "compress": "deflate", "predictor": 3}  # fmt: skip
    src_arr = np.zeros((height, width), dtype="uint8")
    merged.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(merged, "w", **profile) as dst:
        for b, name in enumerate(bands):
            arr = np.full((height, width), np.nan, dtype="float32")
            for batch, (w, s_, e, n), f in files:
                with rasterio.open(f) as src:
                    r0, c0 = round((src.transform.f - n) / RES), round((w - src.transform.c) / RES)
                    h, wd = round((n - s_) / RES), round((e - w) / RES)
                    sub = src.read(b + 1, window=rasterio.windows.Window(c0, r0, wd, h), boundless=True, fill_value=np.nan)
                R0, C0 = round((N - n) / RES), round((w - W) / RES)
                target = arr[R0 : R0 + h, C0 : C0 + wd]
                arr[R0 : R0 + h, C0 : C0 + wd] = np.where(np.isfinite(sub), sub, target)
                if b == 0:
                    src_arr[R0 : R0 + h, C0 : C0 + wd][np.isfinite(sub)] = 1 if batch == "asia_hkh" else 2
            dst.write(arr, b + 1)
            dst.set_band_description(b + 1, name)
    with rasterio.open(source, "w", **dict(profile, count=1, dtype="uint8", nodata=0, predictor=1)) as dst:
        dst.write(src_arr, 1)
    return bands


def asia_cells(merged: Path, source: Path, bands: list[str]) -> pd.DataFrame:
    """Forest cells of the mosaic with all bands, position, cell area (km2) and batch (notebook 14, cell 4)."""
    import rasterio

    with rasterio.open(merged) as s:
        fs = s.read(bands.index("forest_share") + 1)
        rr, cc = np.nonzero(np.isfinite(fs) & (fs > 0))
        cells = pd.DataFrame({k: s.read(i + 1)[rr, cc].astype("float64") for i, k in enumerate(bands)})
    cells["row"], cells["col"] = rr, cc
    cells["lat"], cells["lon"] = N - (rr + 0.5) * RES, W + (cc + 0.5) * RES
    cells["cell_km2"] = (R_KM * math.radians(RES)) ** 2 * np.cos(np.radians(cells["lat"]))
    with rasterio.open(source) as s:
        cells["batch"] = np.where(s.read(1)[rr, cc] == 1, "asia_hkh", "asia_west_south")
    cells["a10"] = cells["forest_share"] * cells["cell_km2"]
    cells["a_assessable"] = (cells["forest_share"] - cells["forest_share_no_exposure"]).clip(lower=0) * cells["cell_km2"]
    return cells


def assign_pathrow(cells: pd.DataFrame, pr: pd.DataFrame, batch_factor: dict[str, float], k: int = 3,
                   tol: float = 5e-4) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Row index into ``pr`` of the path/row behind each cell: among the ``k`` nearest path/row centres the one whose
    availability (times the batch factor) equals the cell's availability band; else the nearest. Returns the index and
    whether the match was by value."""
    from scipy.spatial import cKDTree

    p = pr.reset_index(drop=True)

    def xy(lon, lat):
        return np.column_stack([np.asarray(lon) * np.cos(np.radians(lat)), np.asarray(lat)])

    _, j = cKDTree(xy(p["lon"].values, p["lat"].values)).query(xy(cells["lon"].values, cells["lat"].values), k=k)
    fac = cells["batch"].map(batch_factor).values
    cand = p["availability"].values[j] * fac[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = np.abs(cand / cells["availability"].values[:, None] - 1) < tol
    first = np.where(hit.any(1), hit.argmax(1), 0)
    return j[np.arange(len(j)), first], hit.any(1)


def raw_trends(d: dict, in_set: np.ndarray, pts: np.ndarray, harmonics: int = 2) -> dict[str, np.ndarray]:
    """Raw NIR and NIRv trends (per year; Theil-Sen after two harmonics, at least 20 observations) for the points ``pts``,
    for points that the stack correction does not cover (the flat control points, stratum 9)."""
    from topocorr import _reference as ref

    raw = d["data"]
    out = {k: np.full(pts.size, np.nan) for k in ("raw_nir", "raw_nirv")}
    for k in np.flatnonzero(pts):
        use = d["usable"][:, k] & in_set & (raw["nir"][:, k] > 0) & (raw["red"][:, k] > 0)
        if use.sum() < C.MIN_OBS:
            continue
        y = d["years"][use]
        nir, red = raw["nir"][use, k], raw["red"][use, k]
        out["raw_nir"][k] = ref.theil_sen(y, ref.deseasonalise(y, nir, harmonics))
        out["raw_nirv"][k] = ref.theil_sen(y, ref.deseasonalise(y, (nir - red) / (nir + red) * nir, harmonics))
    return out

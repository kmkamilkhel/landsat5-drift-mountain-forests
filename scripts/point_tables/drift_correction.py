"""West-minus-east trend differences of stable forest, raw and corrected, over the full Landsat 5 and 7 records.

    python drift_correction.py <tile> [<tile> ...]        NDVI and NIR  -> drift_correction.json
    python drift_correction.py indices <tile> [...]       NIRv and EVI  -> drift_indices.json
    python drift_correction.py report | report-indices    print the table of all tiles (x 1e-4 per year)

Inputs (local_models.py, in Datasets/03_analysis_ready/tile_points/<tile>/ unless POINT_TABLES_DIR is set): the
Landsat 5/7 point table, model_density_tm.json and results_tm.json (block size). No Earth Engine.
Stable forest points on slopes >= 10 degrees, east-facing (aspect 45-135) and west-facing (225-315). Corrections are
cross-validated: 5 folds of spatial blocks, models fitted on the other folds. Per point and sensor set (Landsat 5,
Landsat 7, and both from 2000 to the last Landsat 5 scene): Theil-Sen slope of the deseasonalised series
(2 harmonics), as topocorr.diagnose computes it,
- raw and scsc-stack on the same observations,
- per-image SCS+C on its own observations (per-image fits that fail drop the image),
- the illumination-predicted trend (drift artefact of topocorr's diagnose, full-tile stack model).
Reports the W - E difference of the median trends with a 95 % interval from 1,000 block resamples.
What it produces: Datasets/03_analysis_ready/tile_drift/<tile>/drift_correction.json and drift_indices.json (or
TILE_DRIFT_DIR). Used by: notebook 20 (Fig. 6, Table 4, the full-record rows of the full west-minus-east table in the Supplement) and
notebooks 21 and 23.

The tables of the paper were computed on 2026-11-12 with topocorr at commit f4eede5. This version calls topocorr
0.1.0, where the predicted trend is returned as drift_trend (the same quantity as before).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import local_models as L
import topocorr
from topocorr import _reference as ref

ROOT = Path(__file__).resolve().parents[2]
DRIFT = Path(os.environ.get("TILE_DRIFT_DIR", ROOT / "Datasets" / "03_analysis_ready" / "tile_drift"))
MIN_OBS = 20
MIN_SLOPE = 10.0
BOOT = 1000
CORRECTED = ("nir", "red", "blue")
# variable -> bands it needs; NIR is a band trend, the others are indices
NEEDS = {"ndvi": ("nir", "red"), "nir": ("nir", "red"), "nirv": ("nir", "red"), "evi": ("nir", "red", "blue")}
OUT = {("ndvi", "nir"): "drift_correction.json", ("nirv", "evi"): "drift_indices.json"}


def trend(years, values):
    return ref.theil_sen(years, ref.deseasonalise(years, values, 2))


def corrected_cv(d, fold, method):
    """Bands corrected with models fitted on the other folds (cross-validated)."""
    out = {b: np.full(d["ci"].shape, np.nan) for b in CORRECTED}
    done = {b: np.zeros(d["ci"].shape, bool) for b in CORRECTED}
    for k in range(L.FOLDS):
        train, test = fold != k, fold == k
        model = L.model_from_points(d, train, L.MIN_PIXELS // 2) if method == "scsc-stack" else None
        o, dn = L.correct(d, model, train, method, L.MIN_PIXELS // 2)
        for b in out:
            out[b][:, test] = o[b][:, test]
            done[b][:, test] = dn[b][:, test]
    return out, done


def boot_diff(values, west, east, block, rng):
    """W - E difference of medians, and its 95 % interval from resampling blocks."""
    ok = np.isfinite(values)
    w, e = west & ok, east & ok
    if w.sum() < 10 or e.sum() < 10:
        return None
    est = float(np.median(values[w]) - np.median(values[e]))
    ids = np.unique(block[w | e])
    members = {b: np.flatnonzero((block == b) & (w | e)) for b in ids}
    diffs = []
    for _ in range(BOOT):
        pick = np.concatenate([members[b] for b in rng.choice(ids, ids.size)])
        pw, pe = pick[w[pick]], pick[e[pick]]
        if pw.size and pe.size:
            diffs.append(np.median(values[pw]) - np.median(values[pe]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"w_minus_e": est, "ci95": [float(lo), float(hi)], "n_west": int(w.sum()), "n_east": int(e.sum()),
            "median_west": float(np.median(values[w])), "median_east": float(np.median(values[e]))}  # fmt: skip


def value(var, b):
    if var == "nir":
        return b["nir"]
    if var == "evi":
        return ref.index("evi", b)
    nd = (b["nir"] - b["red"]) / (b["nir"] + b["red"])
    return nd * b["nir"] if var == "nirv" else nd


def run(tile, variables=("ndvi", "nir")):
    t0 = time.time()
    d = L.load(tile, "tm")
    pts = d["pts"]
    codes = pts["stratum"].astype(int)
    forest = np.isin(codes // 10, (10, 11, 12, 13)) & (pts["loss"] == 0)
    aspect = pts["aspect"]
    steep = pts["slope"] >= MIN_SLOPE
    east = forest & steep & (aspect >= 45) & (aspect < 135)
    west = forest & steep & (aspect >= 225) & (aspect < 315)
    x, y = L.utm_xy(pts)
    size = json.loads((L.POINTS / tile / "results_tm.json").read_text(encoding="utf-8"))["block_size_m"]
    fold, _ = L.blocks(x, y, size)
    block = np.floor((x - x.min()) / size).astype(int) * 1000 + np.floor((y - y.min()) / size).astype(int)

    stack, stack_done = corrected_cv(d, fold, "scsc-stack")
    image, image_done = corrected_cv(d, fold, "scsc-image")
    full = topocorr.load_model(L.POINTS / tile / "model_density_tm.json")
    years = d["time"] / 1000 / 86400 / 365.25 + 1970
    sensor = np.array([im["sensor"] for im in d["images"]])
    raw = d["data"]

    c_cache = {}

    def c_of(code):
        if code not in c_cache:
            c_cache[code] = {b: np.array([full.c(b, code, z) for z in d["zen"]], dtype=float) for b in CORRECTED}
        return c_cache[code]

    def ok(bands, k, src, done=None):
        m = np.ones(len(years), bool)
        for b in bands:
            m &= src[b][:, k] > 0
            if done is not None:
                m &= done[b][:, k]
        return m

    result = {"tile": tile, "block_size_m": size, "min_slope": MIN_SLOPE, "sensors": {}}
    rng = np.random.default_rng(0)
    l5_end = years[sensor == "L5"].max()
    overlap = (years >= 2000) & (years <= l5_end)  # both sensors over the same years
    sets = {"L5": sensor == "L5", "L7": sensor == "L7",
            "L5 2000+": (sensor == "L5") & overlap, "L7 2000+": (sensor == "L7") & overlap}  # fmt: skip
    keys = [k for v in variables for k in (f"raw_{v}", f"stack_{v}")] + [f"image_{v}" for v in variables]
    keys += [f"artefact_{v}" for v in variables if v != "nir"]
    for s, in_s in sets.items():
        tr = {k: np.full(codes.size, np.nan) for k in keys}
        n_obs = np.zeros(codes.size)
        for k in np.flatnonzero(east | west):
            for v in variables:
                need = NEEDS[v]
                base = d["usable"][:, k] & in_s & ok(need, k, raw)
                use = base & ok(need, k, stack, stack_done)
                if v == variables[0]:
                    n_obs[k] = use.sum()
                if use.sum() >= MIN_OBS:
                    yr = years[use]
                    tr[f"raw_{v}"][k] = trend(yr, value(v, {b: raw[b][use, k] for b in need}))
                    tr[f"stack_{v}"][k] = trend(yr, value(v, {b: stack[b][use, k] for b in need}))
                    if v != "nir":
                        c = c_of(int(codes[k]))
                        if all(np.all(c[b][use] >= 0) for b in need):
                            r = ref.diagnose_pixel(years, {b: raw[b][:, k] for b in need}, d["ci"][:, k], d["zen"],
                                                   {b: c[b] for b in need}, index_name=v,
                                                   usable=use)  # fmt: skip
                            tr[f"artefact_{v}"][k] = r["drift_trend"]
                use_i = base & ok(need, k, image, image_done)
                if use_i.sum() >= MIN_OBS:
                    tr[f"image_{v}"][k] = trend(years[use_i], value(v, {b: image[b][use_i, k] for b in need}))
        res = {"images": int(in_s.sum()), "median_n_obs": float(np.median(n_obs[east | west]))}
        for key in keys:
            res[key] = boot_diff(tr[key], west, east, block, rng)
        result["sensors"][s] = res
        v0 = variables[0]
        f = res[f"raw_{v0}"], res[f"stack_{v0}"]
        if f[0] and f[1]:
            L.log(f"{tile} {s}: {v0} W-E raw {1e4 * f[0]['w_minus_e']:+.2f} -> stack {1e4 * f[1]['w_minus_e']:+.2f} (x1e-4/yr)")
    result["runtime_s"] = round(time.time() - t0)
    (DRIFT / tile).mkdir(parents=True, exist_ok=True)
    (DRIFT / tile / OUT[tuple(variables)]).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


UNITS = {"ndvi": "NDVI/yr", "nir": "reflectance/yr", "nirv": "NIRv/yr", "evi": "EVI/yr"}
TILES = ["kalam", "ghandruk", "centovalli", "hj_andrews", "tapanti", "aizu", "huilohuilo", "haast", "podocarpus"]


def report(tiles, variables=("ndvi", "nir")):
    """Markdown table of all tiles' results (x 1e-4 per year)."""
    lines = []
    for var in variables:
        lines.append(f"\n### W - E difference of median {var.upper()} trend ({UNITS[var]} × 10⁻⁴; 95 % block-bootstrap interval)\n")
        art = var != "nir"
        cols = ["raw", "scsc-stack", "scsc-image"] + (["predicted artefact"] if art else [])
        lines.append("| Tile | sensor | images | n W / E | " + " | ".join(cols) + " |")
        lines.append("|---|---|---|---|" + "---|" * len(cols))
        for t in tiles:
            f = DRIFT / t / OUT[tuple(variables)]
            if not f.exists():
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            for s, v in r["sensors"].items():
                keys = [f"raw_{var}", f"stack_{var}", f"image_{var}"] + ([f"artefact_{var}"] if art else [])
                cells = []
                for k in keys:
                    x = v.get(k)
                    cells.append("-" if not x else f"{1e4 * x['w_minus_e']:+.2f} [{1e4 * x['ci95'][0]:+.2f}, {1e4 * x['ci95'][1]:+.2f}]")
                n = v.get(f"raw_{var}")
                nn = f"{n['n_west']} / {n['n_east']}" if n else "-"
                lines.append(f"| {t} | {s} | {v['images']} | {nn} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["report"]:
        report(TILES)
    elif args == ["report-indices"]:
        report(TILES, ("nirv", "evi"))
    elif args[:1] == ["indices"]:
        for t in args[1:]:
            run(t, ("nirv", "evi"))
    else:
        for t in args:
            run(t)

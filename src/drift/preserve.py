"""Does the terrain correction keep real west-east change? Per-point trends of one tile for Landsat 5 and Landsat 7
over the years both recorded, raw and corrected, with the full-model illumination terms of topocorr's diagnose.

Every series of a point (raw, scsc-stack, mixed bands, illumination terms) uses the same observations: usable, in the
set, bands > 0 before and after the stack correction. scsc-image uses its own observations (failed fits drop images).
"""

from __future__ import annotations

import numpy as np
import topocorr
from topocorr import _reference as ref

from . import cvcorrect as C

VARIABLES = ("nir", "red", "ndvi", "nirv")
PEAK_MONTHS = {"north": (6, 7, 8, 9), "south": (12, 1, 2, 3)}


def months(d: dict) -> np.ndarray:
    return np.array([np.datetime64(int(t), "ms").astype("datetime64[M]").astype(int) % 12 + 1 for t in d["time_ms"]])


def image_sets(d: dict) -> dict[str, np.ndarray]:
    """Image sets over the common years: Landsat 5 from 2000 to its last image, Landsat 7 in Landsat 5's years;
    both also restricted to the peak-season months."""
    yrs, s = d["years"], d["sensor"]
    l5_end = yrs[s == "L5"].max()
    window = (yrs >= 2000) & (yrs <= l5_end)
    yint = np.floor(yrs).astype(int)
    l5_years = np.unique(yint[(s == "L5") & window])
    peak = np.isin(months(d), PEAK_MONTHS["north" if np.mean(d["pts"]["lat"]) >= 0 else "south"])
    l5 = (s == "L5") & window
    l7 = (s == "L7") & window & np.isin(yint, l5_years)
    return {"L5": l5, "L7": l7, "L5 peak": l5 & peak, "L7 peak": l7 & peak}


def point_trends(d: dict, stack: tuple, image: tuple, in_set: np.ndarray, model, harmonics: int = 2) -> dict[str, np.ndarray]:
    """Per-point trends (per year) for one image set. Keys: '<source>_<variable>' with sources raw, stack, image,
    nirv_stacknir (corrected NIR, raw red), nirv_stackred (raw NIR, corrected red), and the full-model diagnose terms
    drift (predicted artefact), flat (trend of rho / F, the full-model correction without the SCS slope term).
    ``harmonics`` = 0 fits the trend without removing a seasonal cycle (for short within-season windows). ``in_set`` is
    an image mask, or an image x point mask."""

    def trend(y, v):
        return ref.theil_sen(y, ref.deseasonalise(y, v, harmonics) if harmonics else v)

    raw = d["data"]
    (sb, sd), (ib, idn) = stack, image
    codes = d["pts"]["stratum"].astype(int)
    yrs = d["years"]
    n = codes.size
    out: dict[str, np.ndarray] = {}

    def put(key, k, v):
        out.setdefault(key, np.full(n, np.nan))[k] = v

    c_cache: dict[int, dict] = {}
    for k in np.flatnonzero(d["west"] | d["east"]):
        inset = in_set[:, k] if in_set.ndim == 2 else in_set  # 2-D: a per-point observation mask (matched pairs)
        base = d["usable"][:, k] & inset & C.positive(raw, ("nir", "red"), k)
        use = base & C.positive(sb, ("nir", "red"), k, sd)
        put("n_obs", k, use.sum())
        if use.sum() >= C.MIN_OBS:
            y = yrs[use]
            r = {b: raw[b][use, k] for b in ("nir", "red")}
            s = {b: sb[b][use, k] for b in ("nir", "red")}
            for v in VARIABLES:
                put(f"raw_{v}", k, trend(y, C.value(v, r)))
                put(f"stack_{v}", k, trend(y, C.value(v, s)))
            put("nirv_stacknir", k, trend(y, C.value("nirv", {"nir": s["nir"], "red": r["red"]})))
            put("nirv_stackred", k, trend(y, C.value("nirv", {"nir": r["nir"], "red": s["red"]})))
            code = int(codes[k])
            if code not in c_cache:
                c_cache[code] = {b: np.array([model.c(b, code, z) for z in d["zen"]], dtype=float) for b in ("nir", "red")}
            c = c_cache[code]
            if all(np.all(np.isfinite(c[b][use]) & (c[b][use] >= 0)) for b in c):
                for v in ("nir", "red", "ndvi", "nirv"):
                    bands = ("nir",) if v == "nir" else ("red",) if v == "red" else ("nir", "red")
                    F = {b: ref.illumination_factor(d["ci"][use, k], d["zen"][use], c[b][use]) for b in bands}
                    flat = {b: float(np.median(r[b] / F[b])) for b in bands}
                    put(f"drift_{v}", k, trend(y, C.value(v, {b: F[b] * flat[b] for b in bands})))
                    put(f"flat_{v}", k, trend(y, C.value(v, {b: r[b] / F[b] for b in bands})))
        use_i = base & C.positive(ib, ("nir", "red"), k, idn)
        if use_i.sum() >= C.MIN_OBS:
            y = yrs[use_i]
            for v in VARIABLES:
                put(f"image_{v}", k, trend(y, C.value(v, {b: ib[b][use_i, k] for b in ("nir", "red")})))
    return out


def yearly_series(d: dict, sensor: str, mode: str, stack: tuple | None = None, model=None,
                  min_points: int = 0) -> dict[int, float]:
    """Yearly W - E difference of the deseasonalised NIRv (the estimator of the Supplement's yearly W - E figure, notebook 21).

    Each point's series over the sensor's full record is deseasonalised (two harmonics); ``mode`` 'raw' uses the
    raw bands, 'stack' the cross-validated stack-corrected bands, 'predicted-removed' the raw series minus the
    full-model drift series F * rho_flat (as notebook 21). The point median per calendar year is taken (years with
    >= 3 images) and the W - E difference of those medians returned, for years with at least ``min_points`` west
    and east points."""
    yrs, s = d["years"], d["sensor"]
    raw = d["data"]
    codes = d["pts"]["stratum"].astype(int)
    resid = np.full(d["ci"].shape, np.nan)
    c_cache: dict[int, dict] = {}
    for k in np.flatnonzero(d["west"] | d["east"]):
        use = (s == sensor) & d["usable"][:, k] & C.positive(raw, ("nir", "red"), k)
        if mode == "stack":
            use &= C.positive(stack[0], ("nir", "red"), k, stack[1])
        if mode == "predicted-removed":
            code = int(codes[k])
            if code not in c_cache:
                c_cache[code] = {b: np.array([model.c(b, code, z) for z in d["zen"]], dtype=float) for b in ("nir", "red")}
            c = c_cache[code]
            if use.sum() < C.MIN_OBS or any(np.any(~(c[b][use] >= 0)) for b in c):
                continue
        if use.sum() < C.MIN_OBS:
            continue
        y = yrs[use]
        src = stack[0] if mode == "stack" else raw
        b = {q: src[q][use, k] for q in ("nir", "red")}
        series = ref.deseasonalise(y, C.value("nirv", b), 2)
        if mode == "predicted-removed":
            F = {q: ref.illumination_factor(d["ci"][use, k], d["zen"][use], c[q][use]) for q in b}
            flat = {q: np.median(b[q] / F[q]) for q in b}
            series = series - ref.deseasonalise(y, C.value("nirv", {q: F[q] * flat[q] for q in b}), 2)
        resid[use, k] = series
    yint = np.floor(yrs).astype(int)
    out = {}
    for yv in np.unique(yint[s == sensor]):
        m = (s == sensor) & (yint == yv)
        if m.sum() < 3:
            continue
        with np.errstate(all="ignore"):
            r = np.nanmedian(resid[m], axis=0)
        w, e = d["west"] & np.isfinite(r), d["east"] & np.isfinite(r)
        if w.sum() < max(min_points, 1) or e.sum() < max(min_points, 1):
            continue
        out[int(yv)] = float(np.median(r[w]) - np.median(r[e]))
    return out


def uniform_trend_test(d: dict, in_set: np.ndarray, model, tau_per_year: float) -> dict[str, np.ndarray]:
    """NIR on the real geometry and observations of the set, with one flat-ground trend for every point (no west-east
    difference in canopy change): rho = F * (rho_flat + tau * (t - mean t)), rho_flat the point's median rho / F.
    Returns per-point trends of that series ('uniform') and of F * rho_flat alone ('drift')."""
    raw = d["data"]
    codes = d["pts"]["stratum"].astype(int)
    yrs = d["years"]
    out = {k: np.full(codes.size, np.nan) for k in ("uniform", "drift", "mean_F")}
    for k in np.flatnonzero(d["west"] | d["east"]):
        use = d["usable"][:, k] & in_set & (raw["nir"][:, k] > 0)
        c = np.array([model.c("nir", int(codes[k]), z) for z in d["zen"][use]], dtype=float)
        if use.sum() < C.MIN_OBS or np.any(~(c >= 0)):
            continue
        y = yrs[use]
        F = ref.illumination_factor(d["ci"][use, k], d["zen"][use], c)
        flat = np.median(raw["nir"][use, k] / F)
        out["uniform"][k] = C.trend(y, F * (flat + tau_per_year * (y - y.mean())))
        out["drift"][k] = C.trend(y, F * flat)
        out["mean_F"][k] = F.mean()
    return out


def uniform_trend_test_nirv(d: dict, in_set: np.ndarray, model, tau_per_year: dict) -> dict[str, np.ndarray]:
    """As :func:`uniform_trend_test` for NIRv: NIR and red each get one flat-ground trend for every point
    (``tau_per_year['nir']``, ``tau_per_year['red']``), so west and east have no difference in canopy change."""
    raw = d["data"]
    codes = d["pts"]["stratum"].astype(int)
    yrs = d["years"]
    out = {k: np.full(codes.size, np.nan) for k in ("uniform", "drift")}
    for k in np.flatnonzero(d["west"] | d["east"]):
        use = d["usable"][:, k] & in_set & C.positive(raw, ("nir", "red"), k)
        if use.sum() < C.MIN_OBS:
            continue
        c = {b: np.array([model.c(b, int(codes[k]), z) for z in d["zen"][use]], dtype=float) for b in ("nir", "red")}
        if any(np.any(~(c[b] >= 0)) for b in c):
            continue
        y = yrs[use]
        F = {b: ref.illumination_factor(d["ci"][use, k], d["zen"][use], c[b]) for b in c}
        flat = {b: np.median(raw[b][use, k] / F[b]) for b in c}
        out["uniform"][k] = C.trend(y, C.value("nirv", {b: F[b] * (flat[b] + tau_per_year[b] * (y - y.mean())) for b in c}))
        out["drift"][k] = C.trend(y, C.value("nirv", {b: F[b] * flat[b] for b in c}))
    return out


def month_counts(d: dict, in_set: np.ndarray) -> dict:
    """Images per calendar year and month in a set."""
    yint = np.floor(d["years"]).astype(int)
    mon = months(d)
    return {(int(y), int(m)): int(((yint == y) & (mon == m) & in_set).sum()) for y in np.unique(yint[in_set]) for m in range(1, 13)}


def run_tile(folder, tile: str) -> dict:
    """All per-point trends of one tile (arrays per image set), the yearly series and the uniform-trend test."""
    d = C.load(folder, tile)
    model = topocorr.load_model(d["full_model_path"])
    stack = C.corrected_cv(d, "scsc-stack")
    image = C.corrected_cv(d, "scsc-image")
    sets = image_sets(d)
    trends = {name: point_trends(d, stack, image, m, model) for name, m in sets.items()}
    for name in ("L5 peak", "L7 peak"):
        trends[f"{name} no harmonics"] = point_trends(d, stack, image, sets[name], model, harmonics=0)
    yearly = {}
    for sensor in ("L5", "L7"):
        for mode in ("raw", "stack", "predicted-removed"):
            for mp in (0, 30):
                yearly[(sensor, mode, mp)] = yearly_series(d, sensor, mode, stack, model, mp)
    uniform = {}
    for name in ("L5", "L7"):
        flat = trends[name].get("flat_nir")
        tau = float(np.nanmedian(flat[d["west"] | d["east"]])) if flat is not None else np.nan
        uniform[name] = {"tau": tau, **(uniform_trend_test(d, sets[name], model, tau) if np.isfinite(tau) else {})}
    counts = {name: month_counts(d, sets[name]) for name in ("L5", "L7")}
    return {"tile": tile, "west": d["west"], "east": d["east"], "block": d["block"], "sets": sets,
            "trends": trends, "yearly": yearly, "uniform": uniform, "counts": counts,
            "l5_end": float(d["years"][d["sensor"] == "L5"].max())}  # fmt: skip

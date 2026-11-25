"""Synthetic Landsat series with known truth on the real geometry and observation masks of a tile.

Used for the change-preservation test (truth from the stack model's own illumination response) and the
test with a truth the correction does not assume (truth from other illumination models, DEM noise, aspect-dependent phenology and cloud gaps).

Truth: rho_b(t) = rho_flat_b(t) * R_b(t) + noise, with rho_flat_b(t) = base_b * season_b(t) * veg_b(t), base_b the
point's median flat-ground reflectance in the real data, R_b the illumination response of the truth model and the
vegetation factor of the scenario. Corrections see the synthetic bands, the geometry of the 'seen' DEM, and refit their
models per fold. The true trend of a point is the trend of the noise-free rho_flat series (same estimator, same
observations as the corrected series).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import kendalltau
from topocorr import _reference as ref

from . import cvcorrect as C

SIM_BANDS = ("blue", "red", "nir")
NOISE = {"nir": 0.010, "red": 0.003, "blue": 0.003}  # as in the Supplement section on the synthetic test of change preservation
SEASON_AMP = {"nir": 0.10, "red": 0.20, "blue": 0.20}  # relative amplitude of the annual cycle (red and blue opposite to NIR)
VEG_RATE = 0.01  # relative NIR change per year for greening (red changes by the opposite amount)
DIST_YEAR, DIST_NIR, DIST_RED, RECOVERY_YEARS = 2000.0, 0.70, 1.50, 5.0
DIST_SHARE = 0.30
DEM_GRADIENT_SD = 0.057  # per gradient component; Copernicus GLO-30 vertical error 2.4 m (4 m LE90 / 1.645), 30 m spacing
PHENO_AMP, PHENO_SHIFT_DAYS = 0.30, 15.0  # west-facing: amplitude x (1 + 0.30), peak 15 days later; east-facing the opposite
CLOUD_IMAGE_DROP, CLOUD_POINT_DROP = 0.25, 0.25
NONLINEAR_GAMMA = 1.5


# ---- geometry ------------------------------------------------------------------------------------------------


def doy(d: dict) -> np.ndarray:
    t = d["time_ms"].astype("datetime64[ms]")
    return (t - t.astype("datetime64[Y]")).astype("timedelta64[D]").astype(float) + 1


def stable_angles(d: dict, harmonics: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Sun zenith and azimuth of every image replaced by a smooth function of day of year fitted to the Landsat 7
    images of the tile: illumination that repeats every year, without the overpass drift of either sensor."""
    x = doy(d) / 365.25
    design = ref.harmonic_design(x, harmonics)
    l7 = d["sensor"] == "L7"
    out = []
    for a in (d["zen"], d["azi"]):
        beta = np.linalg.lstsq(design[l7], a[l7], rcond=None)[0]
        out.append(design @ beta)
    return out[0], out[1]


def cos_i(zen: np.ndarray, azi: np.ndarray, slope: np.ndarray, aspect: np.ndarray) -> np.ndarray:
    z, s = np.radians(zen)[:, None], np.radians(slope)[None, :]
    return np.cos(z) * np.cos(s) + np.sin(z) * np.sin(s) * np.cos(np.radians(azi)[:, None] - np.radians(aspect)[None, :])


def noisy_terrain(slope: np.ndarray, aspect: np.ndarray, sd: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Slope and aspect from gradient components with independent errors of standard deviation ``sd``."""
    t = np.tan(np.radians(slope))
    p, q = t * np.sin(np.radians(aspect)) + rng.normal(0, sd, slope.size), t * np.cos(np.radians(aspect)) + rng.normal(0, sd, slope.size)
    return np.degrees(np.arctan(np.hypot(p, q))), np.degrees(np.arctan2(p, q)) % 360


# ---- truth ---------------------------------------------------------------------------------------------------


def c_matrix(model, d: dict, zen: np.ndarray, band: str) -> np.ndarray:
    """Stack-model c (images x points) for the points' strata at the given zeniths; NaN where no curve."""
    codes = d["pts"]["stratum"].astype(int)
    out = np.full((zen.size, codes.size), np.nan)
    for code in np.unique(codes):
        try:
            cv = model.c(band, int(code), zen)
        except Exception:  # stratum without a curve (flat ground, code 9)
            continue
        out[:, codes == code] = np.asarray(cv, dtype=float)[:, None]
    return out


def base_levels(d: dict, model) -> dict[str, np.ndarray]:
    """Median flat-ground reflectance of each point in the real data (stratum median where a point has none)."""
    codes = d["pts"]["stratum"].astype(int)
    out = {}
    for b in SIM_BANDS:
        c = c_matrix(model, d, d["zen"], b)
        F = ref.illumination_factor(d["ci"], d["zen"][:, None], c)
        v = np.where(d["usable"] & (d["ci"] > 0.1) & (d["data"][b] > 0), d["data"][b] / F, np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(v, axis=0)
        for code in np.unique(codes):
            sel = codes == code
            fill = np.nanmedian(med[sel]) if np.isfinite(med[sel]).any() else np.nanmedian(med)
            med[sel & ~np.isfinite(med)] = fill
        out[b] = np.clip(med, 0.005, None)
    return out


def response(model_name: str, ci: np.ndarray, zen: np.ndarray, c: np.ndarray, k: float | None = None) -> np.ndarray:
    """Illumination response of a slope relative to flat ground under the truth model."""
    cz = np.cos(np.radians(zen))[:, None]
    if model_name in ("matched", "dem_noise", "aspect_phenology", "cloud_gaps"):
        return (ci + c) / (cz + c)
    if model_name == "nonlinear":
        return ((ci + c) / (cz + c)) ** NONLINEAR_GAMMA
    if model_name == "minnaert":
        return np.clip(ci / cz, 1e-3, None) ** k
    raise ValueError(model_name)


def minnaert_k(d: dict) -> dict[str, float]:
    """Minnaert constant per band from the real data: median over images of the slope of log(rho) on
    log(cos i / cos theta_z) at the forest points."""
    codes = d["pts"]["stratum"].astype(int)
    forest = np.isin(codes // 10, (10, 11, 12, 13)) & (d["pts"]["slope"] >= 5)
    out = {}
    for b in SIM_BANDS:
        ks = []
        for t in range(d["zen"].size):
            x = d["ci"][t] / np.cos(np.radians(d["zen"][t]))
            u = d["usable"][t] & forest & (x > 0.05) & (d["data"][b][t] > 0)
            if u.sum() >= 200:
                ks.append(np.polyfit(np.log(x[u]), np.log(d["data"][b][t, u]), 1)[0])
        out[b] = float(np.median(ks))
    return out


def flat_series(d: dict, base: dict, veg: str, pheno: bool, rng) -> tuple[dict, np.ndarray]:
    """Noise-free flat-ground reflectance (images x points) per band, and the disturbed-point mask."""
    yrs = d["years"]
    x = doy(d) / 365.25
    n = d["pts"]["slope"].size
    codes = d["pts"]["stratum"].astype(int)
    forest = np.isin(codes // 10, (10, 11, 12, 13)) & (d["pts"]["loss"] == 0)
    aspect = d["pts"]["aspect"]
    west = (aspect >= 225) & (aspect < 315)
    east = (aspect >= 45) & (aspect < 135)
    south = np.mean(d["pts"]["lat"]) < 0
    peak = (20.0 if south else 200.0) / 365.25
    amp_scale, shift = np.ones(n), np.zeros(n)
    if pheno:
        amp_scale = np.where(west, 1 + PHENO_AMP, np.where(east, 1 - PHENO_AMP, 1.0))
        shift = np.where(west, PHENO_SHIFT_DAYS, np.where(east, -PHENO_SHIFT_DAYS, 0.0)) / 365.25
    phase = np.cos(2 * np.pi * (x[:, None] - peak - shift[None, :]))
    t0 = yrs - yrs.mean()
    rate = {"stable": 0.0, "green": VEG_RATE, "brown": -VEG_RATE}
    if veg in rate:
        r = np.where(forest, rate[veg], 0.0)
    elif veg == "west_green":
        r = np.where(forest & west, VEG_RATE, 0.0)
    elif veg == "east_green":
        r = np.where(forest & east, VEG_RATE, 0.0)
    elif veg == "disturbance":
        r = np.zeros(n)
    else:
        raise ValueError(veg)
    disturbed = np.zeros(n, bool)
    dist_nir = np.ones((yrs.size, n))
    dist_red = np.ones((yrs.size, n))
    if veg == "disturbance":
        disturbed = forest & (rng.random(n) < DIST_SHARE)
        after = yrs >= DIST_YEAR
        rec = np.where(after, np.exp(-(yrs - DIST_YEAR) / RECOVERY_YEARS), 0.0)[:, None]
        dist_nir = np.where(disturbed[None, :], 1 - (1 - DIST_NIR) * rec * after[:, None], 1.0)
        dist_red = np.where(disturbed[None, :], 1 + (DIST_RED - 1) * rec * after[:, None], 1.0)
    out = {}
    for b in SIM_BANDS:
        sign = 1.0 if b == "nir" else -1.0
        season = 1 + sign * SEASON_AMP[b] * amp_scale[None, :] * phase
        vegf = np.clip(1 + sign * r[None, :] * t0[:, None], 0.2, None)
        dist = dist_nir if b == "nir" else dist_red
        out[b] = base[b][None, :] * season * vegf * dist
    return out, disturbed


def simulate(d: dict, model, truth: str, veg: str, illum: str, seed: int = 0, kmin: dict | None = None) -> dict:
    """Synthetic tile. Returns 'seen' (a tile dict for the corrections: synthetic bands, seen geometry, usable mask),
    'flat' (noise-free flat-ground bands), 'c_true' and 'disturbed'."""
    rng = np.random.default_rng(seed)
    pts = d["pts"]
    zen, azi = (d["zen"], d["azi"]) if illum == "drift" else stable_angles(d)
    ci_true = cos_i(zen, azi, pts["slope"], pts["aspect"])
    base = base_levels(d, model)
    flat, disturbed = flat_series(d, base, veg, pheno=truth in ("aspect_phenology", "all"), rng=rng)
    usable = d["usable"] & (ci_true > 0.1)
    if truth in ("cloud_gaps", "all"):
        usable &= (rng.random(zen.size) >= CLOUD_IMAGE_DROP)[:, None]
        usable &= rng.random(usable.shape) >= CLOUD_POINT_DROP
    # "all": the Minnaert response (k from the tile data) with DEM noise, aspect phenology and cloud gaps
    core = "minnaert" if truth == "all" else "matched" if truth in ("dem_noise", "aspect_phenology", "cloud_gaps") else truth
    data = {b: d["data"][b].copy() for b in C.BANDS}
    c_true = {}
    for b in SIM_BANDS:
        c_true[b] = c_matrix(model, d, zen, b)
        resp = response(core, ci_true, zen, c_true[b], (kmin or {}).get(b))
        sim = flat[b] * resp + rng.normal(0, NOISE[b], flat[b].shape)
        data[b] = np.where(usable & np.isfinite(resp), sim, np.nan)
    usable &= np.isfinite(data["nir"]) & np.isfinite(data["red"])
    seen_slope, seen_aspect = pts["slope"], pts["aspect"]
    if truth in ("dem_noise", "all"):
        seen_slope, seen_aspect = noisy_terrain(pts["slope"], pts["aspect"], DEM_GRADIENT_SD, rng)
    seen = dict(d)
    seen["pts"] = dict(pts, slope=seen_slope, aspect=seen_aspect)
    seen.update(data=data, usable=usable, zen=zen, azi=azi, ci=cos_i(zen, azi, seen_slope, seen_aspect))
    # the stack model reads the zenith of each image from the image list
    seen["images"] = [dict(im, zenith=float(z), azimuth=float(a)) for im, z, a in zip(d["images"], zen, azi, strict=True)]
    return {"seen": seen, "flat": flat, "c_true": c_true, "ci_true": ci_true, "zen": zen, "disturbed": disturbed}


def oracle_flat(sim: dict) -> tuple[dict, dict]:
    """Division by F = (cos i + c) / (cos theta_z + c) with the true c and the seen geometry: the flat-ground
    normalisation of the truth itself, without the cos s factor of SCS+C."""
    s = sim["seen"]
    cz = np.cos(np.radians(s["zen"]))[:, None]
    out, done = {}, {}
    for b in C.CORRECTED:
        c = sim["c_true"][b]
        out[b] = s["data"][b] * (cz + c) / (s["ci"] + c)
        done[b] = s["usable"] & np.isfinite(out[b]) & (c >= 0)
    return out, done


def oracle(sim: dict) -> tuple[dict, dict]:
    """SCS+C with the true c and the seen geometry (topocorr's formula; normalises to cos s cos theta_z + c)."""
    s = sim["seen"]
    cos_s = np.cos(np.radians(s["pts"]["slope"]))[None, :]
    cz = np.cos(np.radians(s["zen"]))[:, None]
    out, done = {}, {}
    for b in C.CORRECTED:
        c = sim["c_true"][b]
        out[b] = s["data"][b] * (cos_s * cz + c) / (s["ci"] + c)
        done[b] = s["usable"] & np.isfinite(out[b]) & (c >= 0)
    return out, done


# ---- evaluation ----------------------------------------------------------------------------------------------


def evaluate(d: dict, sim: dict, methods: dict, sets: dict, indices=("nirv", "nir")) -> dict:
    """Per-point trends (per year) of each method and of the truth, on observations valid in every method.

    Returns {set: {index: {name: array}}} with names: 'true', each method, and 'p_<method>' (Mann-Kendall p-value of the
    deseasonalised series, Kendall's tau against time)."""
    seen, flat = sim["seen"], sim["flat"]
    yrs = d["years"]
    pts_eval = np.flatnonzero(d["west"] | d["east"])
    out = {}
    for sname, in_set in sets.items():
        res = {v: {k: np.full(d["west"].size, np.nan) for k in ["true", *methods, *(f"p_{m}" for m in methods)]} for v in indices}
        res["n_usable"] = np.zeros(d["west"].size)
        res["n_common"] = np.zeros(d["west"].size)
        for k in pts_eval:
            use = in_set & seen["usable"][:, k]
            res["n_usable"][k] = (use & C.positive(methods["raw"][0], ("nir", "red"), k)).sum() if "raw" in methods else use.sum()
            for m, (bands, done) in methods.items():
                use &= C.positive(bands, ("nir", "red"), k, done)
            res["n_common"][k] = use.sum()
            if use.sum() < C.MIN_OBS:
                continue
            y = yrs[use]
            for v in indices:
                tv = C.value(v, {b: flat[b][use, k] for b in ("nir", "red")})
                res[v]["true"][k] = C.trend(y, tv)
                for m, (bands, _) in methods.items():
                    series = ref.deseasonalise(y, C.value(v, {b: bands[b][use, k] for b in ("nir", "red")}), 2)
                    res[v][m][k] = ref.theil_sen(y, series)
                    res[v][f"p_{m}"][k] = kendalltau(y, series).pvalue
        out[sname] = res
    return out


def disturbance_metrics(d: dict, sim: dict, methods: dict, in_set: np.ndarray, index: str = "nirv") -> dict:
    """At disturbed points: drop (median of the deseasonalised series in the 2 years after minus the 2 years before
    the event) and recovery (Theil-Sen over the 8 years after the event), for each method and the truth."""
    seen, flat = sim["seen"], sim["flat"]
    yrs = d["years"]
    pts = np.flatnonzero(sim["disturbed"] & (d["west"] | d["east"]))
    names = ["true", *methods]
    out = {f"{q}_{m}": np.full(d["west"].size, np.nan) for q in ("drop", "recovery") for m in names}
    for k in pts:
        use = in_set & seen["usable"][:, k]
        for m, (bands, done) in methods.items():
            use &= C.positive(bands, ("nir", "red"), k, done)
        if use.sum() < C.MIN_OBS:
            continue
        y = yrs[use]
        before = (y >= DIST_YEAR - 2) & (y < DIST_YEAR)
        after = (y >= DIST_YEAR) & (y < DIST_YEAR + 2)
        rec = (y >= DIST_YEAR) & (y < DIST_YEAR + 8)
        if before.sum() < 3 or after.sum() < 3 or rec.sum() < 6:
            continue
        series = {"true": C.value(index, {b: flat[b][use, k] for b in ("nir", "red")})}
        for m, (bands, _) in methods.items():
            series[m] = C.value(index, {b: bands[b][use, k] for b in ("nir", "red")})
        for m, s in series.items():
            # seasonal cycle fitted on the undisturbed years only, so the event does not enter it
            calm = (y < DIST_YEAR) | (y >= DIST_YEAR + 10)
            x = ref.harmonic_design(y, 2)
            beta = np.linalg.lstsq(x[calm], s[calm], rcond=None)[0] if calm.sum() >= 10 else np.linalg.lstsq(x, s, rcond=None)[0]
            ds = s - x[:, 1:] @ beta[1:]
            out[f"drop_{m}"][k] = np.median(ds[after]) - np.median(ds[before])
            out[f"recovery_{m}"][k] = ref.theil_sen(y[rec], ds[rec])
    return out


def run(d: dict, model, truth: str, veg: str, illum: str, variants: dict, sets: dict, seed: int = 0, kmin=None,
        indices=("nirv", "nir")) -> dict:
    """Simulate, correct with every variant (cross-validated refits on the synthetic bands) and evaluate.

    ``variants``: name -> callable(seen) returning (bands, done); 'raw' and 'oracle' are added."""
    t0 = time.time()
    sim = simulate(d, model, truth, veg, illum, seed, kmin)
    seen = sim["seen"]
    methods = {"raw": ({b: seen["data"][b] for b in C.CORRECTED}, None), "oracle": oracle(sim), "oracle F": oracle_flat(sim)}
    runtime = {}
    for name, fn in variants.items():
        t1 = time.time()
        methods[name] = fn(seen)
        runtime[name] = time.time() - t1
    trends = evaluate(d, sim, methods, sets, indices)
    dist = disturbance_metrics(d, sim, methods, sets[next(iter(sets))]) if veg == "disturbance" else None
    return {"truth": truth, "veg": veg, "illum": illum, "trends": trends, "disturbance": dist,
            "disturbed": sim["disturbed"], "runtime": runtime, "seconds": time.time() - t0}


def summarise(trends: dict, west: np.ndarray, east: np.ndarray, method: str, threshold: float = 1e-3) -> dict:
    """Per-point accuracy of one method against the truth (units per year): bias, RMSE, sign reversals (among points
    whose true trend reaches the threshold), Mann-Kendall detections (p < 0.05), magnitude detections (|trend| >=
    threshold), and the W - E difference of median trends for the method and the truth."""
    t, e, p = trends["true"], trends[method], trends[f"p_{method}"]
    ok = np.isfinite(t) & np.isfinite(e)
    big = ok & (np.abs(t) >= threshold)
    we = lambda v: float(np.median(v[west & ok]) - np.median(v[east & ok]))  # noqa: E731
    return {"n": int(ok.sum()), "bias": float(np.median(e[ok] - t[ok])), "rmse": float(np.sqrt(np.mean((e[ok] - t[ok]) ** 2))),
            "sign_reversal": float(np.mean(np.sign(e[big]) != np.sign(t[big]))) if big.any() else np.nan,
            "mk_detect": float(np.mean(p[ok] < 0.05)), "mag_detect": float(np.mean(np.abs(e[ok]) >= threshold)),
            "we_method": we(e), "we_true": we(t)}

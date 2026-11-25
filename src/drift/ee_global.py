"""Earth Engine side of the global exposure run (notebook 07).

Per batch (a lon/lat box): path/row parameters painted from the USGS WRS-2 descending polygons (asset) (one path/row per pixel;
non-assessable path/rows painted first so assessable ones overwrite them), mountain mask from the GMBA asset, forest
from Hansen tree cover 2000 read at 90 m (>= 10 %; >= 30 % as a sensitivity), MERIT terrain only inside the
mask (one cell margin), drift strength P1r and exposure = P1r x A; no exposure where the sun is on both
sides. 1 km summaries plus the scene-weighted MOD13A3 NIRv level.
"""

from __future__ import annotations

import os
import ee

from . import ee_exposure as X
from . import ee_nirv as N

PROJECT_ASSETS = f"projects/{os.environ.get('EE_PROJECT', '')}/assets"
GMBA_ASSET = f"{PROJECT_ASSETS}/gmba_v2_standard_mask"
WRS2_ASSET = f"{PROJECT_ASSETS}/wrs2_descending"  # USGS WRS-2 descending polygons, notebook 06
PARAMS = ["early_utc_h", "late_utc_h", "availability", "assessable", "sun_both_sides"] + [
    f"w_m{m:02d}" for m in range(1, 13)]  # fmt: skip


def params_dict(table) -> dict:
    """Path/row parameters for Earth Engine: "path_row" -> values in PARAMS order; rows without times are left out."""
    out = {}
    for r in table.itertuples():
        vals = [float(getattr(r, p)) for p in PARAMS]
        if all(v == v for v in vals):  # no NaN
            out[f"{r.path}_{r.row}"] = vals
    return out


def painted(params: dict, region: ee.Geometry, footprints: ee.FeatureCollection | None = None) -> ee.Image:
    """Paint the path/row parameters (dict "path_row" -> list in PARAMS order) over ``region``."""
    fc = (footprints or ee.FeatureCollection(WRS2_ASSET)).filterBounds(region)
    pdict = ee.Dictionary(params)

    def attach(f):
        key = ee.Number(f.get("PATH")).toInt().format("%d").cat("_").cat(ee.Number(f.get("ROW")).toInt().format("%d"))
        vals = ee.List(pdict.get(key, ee.List.repeat(-9999, len(PARAMS))))
        return f.set(ee.Dictionary.fromLists(PARAMS, vals))

    fc = fc.map(attach).filter(ee.Filter.neq("early_utc_h", -9999)).sort("assessable")
    return ee.Image.cat([ee.Image().float().paint(fc, p).rename(p) for p in PARAMS])


def pathrow_index(params: dict, region: ee.Geometry, keys: list[str],
                  footprints: ee.FeatureCollection | None = None) -> ee.Image:  # fmt: skip
    """Path/row index (position in ``keys`` + 1) painted from the footprints in the same order as ``painted``, so the
    same path/row wins at every pixel. Stored as a raster, it replaces the 17 vector paints (route C)."""
    fc = (footprints or ee.FeatureCollection(WRS2_ASSET)).filterBounds(region)
    pdict = ee.Dictionary(params)
    idx = ee.Dictionary({k: i + 1 for i, k in enumerate(keys)})

    def attach(f):
        key = ee.Number(f.get("PATH")).toInt().format("%d").cat("_").cat(ee.Number(f.get("ROW")).toInt().format("%d"))
        vals = ee.List(pdict.get(key, ee.List.repeat(-9999, len(PARAMS))))
        return f.set(ee.Dictionary.fromLists(PARAMS, vals)).set("idx", idx.get(key, 0))

    fc = fc.map(attach).filter(ee.Filter.neq("early_utc_h", -9999)).sort("assessable")
    return ee.Image().int16().paint(fc, "idx")


def params_from_index(index: ee.Image, params: dict, keys: list[str], subset: list[str]) -> ee.Image:
    """The PARAMS bands looked up from a path/row index raster; ``subset``: the path/rows that can occur in the area
    (short lists keep the lookup cheap)."""
    subset = [k for k in subset if k in params]
    codes = [keys.index(k) + 1 for k in subset]
    return ee.Image.cat([index.remap(codes, [params[k][j] for k in subset]).float().rename(p)
                         for j, p in enumerate(PARAMS)])  # fmt: skip


def mountain_90m() -> ee.Image:
    return ee.Image().byte().paint(ee.FeatureCollection(GMBA_ASSET), 1).unmask(0).reproject("EPSG:4326", X.GRID_90M)


def batch_image(params: dict, region: ee.Geometry, mountain: ee.Image | None = None,
                footprints: ee.FeatureCollection | None = None, mask_dem: bool = True,
                clip_to: ee.Geometry | None = None, par: ee.Image | None = None) -> ee.Image:  # fmt: skip
    """1 km summary bands of one batch (``mask_dem=False``: terrain everywhere, a reference for tests).

    ``clip_to``: geometry covering every 1 km cell touched by GMBA (the 0.25 degree squares that touch it);
    the 90 m inputs are clipped to it, so Earth Engine computes nothing outside, and every value inside is unchanged
    (notebook 10). Clipping ends the image footprint, so the later ``unmask(0)`` does not refill the area outside.
    The DEM is not clipped, so slopes at the clip edge keep their real neighbours.

    ``par``: the PARAMS bands prepared elsewhere (``params_from_index`` on a path/row index raster); ``mountain``
    can likewise be a stored GMBA raster. Without them the footprints and GMBA are painted from the vector assets.
    """
    par = painted(params, region, footprints) if par is None else par
    tc = ee.Image(X.HANSEN).select("treecover2000").reproject("EPSG:4326", X.GRID_90M)
    mount = mountain_90m() if mountain is None else mountain
    if clip_to is not None:
        par, tc, mount = par.clip(clip_to), tc.clip(clip_to), mount.clip(clip_to)
    f10 = tc.gte(10).And(mount.eq(1)).unmask(0)
    f30 = tc.gte(30).And(mount.eq(1)).unmask(0)
    # two-cell margin: MERIT's grid is half a pixel off GRID_90M, and a one-cell margin masked about 8 % of forest
    # pixels at mask edges (notebook 07 test, 2026-11-13)
    keep = f10.focalMax(2, "square", "pixels").selfMask()
    elev = ee.Image(X.MERIT).select("dem")
    elev = elev.updateMask(keep) if mask_dem else elev
    terrain = ee.Terrain.slope(elev).addBands(ee.Terrain.aspect(elev)).rename(["slope", "aspect"])
    p1r = X._relative_illumination_img(par.select("late_utc_h"), terrain).subtract(
        X._relative_illumination_img(par.select("early_utc_h"), terrain)).reproject("EPSG:4326", X.GRID_90M)  # fmt: skip
    valid = p1r.mask().reduce(ee.Reducer.min()).gt(0).unmask(0)  # exposure computed at this pixel
    ok = par.select("assessable").eq(1).And(par.select("sun_both_sides").eq(0)).unmask(0).multiply(valid)
    e = p1r.multiply(par.select("availability")).unmask(0)
    sun = par.select("sun_both_sides").unmask(0)
    parts = ee.Image.cat([
        f10.rename("f10"), f30.rename("f30"), f10.multiply(ok).rename("f10_ok"), f30.multiply(ok).rename("f30_ok"),
        f10.multiply(par.select("assessable").unmask(0).eq(0)).rename("f10_not_assessable"),
        f10.multiply(sun).rename("f10_sun_both_sides"), f10.multiply(valid.Not()).rename("f10_no_exposure"),
        e.multiply(f10).multiply(ok).rename("e10"), e.abs().multiply(f10).multiply(ok).rename("abs10"),
        e.gt(X.SHARE_THRESHOLD).multiply(f10).multiply(ok).rename("pos10"),
        e.lt(-X.SHARE_THRESHOLD).multiply(f10).multiply(ok).rename("neg10"),
        e.multiply(f30).multiply(ok).rename("e30"), e.abs().multiply(f30).multiply(ok).rename("abs30"),
    ]).reproject("EPSG:4326", X.GRID_90M)  # fmt: skip
    if clip_to is not None:
        parts = parts.clip(clip_to)
    agg = parts.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject("EPSG:4326", X.GRID_1KM)
    a10, a30 = agg.select("f10_ok"), agg.select("f30_ok")
    out = ee.Image.cat([
        agg.select("f10").rename("forest_share"), agg.select("f30").rename("forest_share_30"),
        agg.select("f10_not_assessable").rename("forest_share_not_assessable"),
        agg.select("f10_sun_both_sides").rename("forest_share_sun_both_sides"),
        agg.select("f10_no_exposure").rename("forest_share_no_exposure"),
        agg.select("e10").divide(a10).rename("exposure_mean"), agg.select("abs10").divide(a10).rename("exposure_abs_mean"),
        agg.select("pos10").divide(a10).rename("share_above_005"), agg.select("neg10").divide(a10).rename("share_below_m005"),
        agg.select("e30").divide(a30).rename("exposure_mean_30"), agg.select("abs30").divide(a30).rename("exposure_abs_mean_30"),
        par.select("availability").reproject("EPSG:4326", X.GRID_1KM).rename("availability"),
        _nirv_level(par).rename("nirv_level"),
    ])  # fmt: skip
    return out.updateMask(agg.select("f10").gt(0)).toFloat()


def _nirv_level(par: ee.Image) -> ee.Image:
    """MOD13A3 monthly medians weighted by the path/row's usable Landsat 5 scenes per month."""
    monthly = N.mod13a3_monthly()
    num, den = ee.Image(0), ee.Image(0)
    for m in range(1, 13):
        v = monthly.select(f"nirv_m{m:02d}")
        w = par.select(f"w_m{m:02d}").unmask(0).updateMask(v.mask()).unmask(0)
        num = num.add(v.unmask(0).multiply(w))
        den = den.add(w)
    return num.divide(den.updateMask(den.gt(0))).reproject("EPSG:4326", X.GRID_1KM)

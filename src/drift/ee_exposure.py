"""Earth Engine side of the drift-exposure map (geometry only, no reflectance).

Per path/row: the median UTC overpass time of the usable Landsat 5 scenes in the early (1995-1996) and late
(2006-2007) orbit and the availability A (computed locally from the scene metadata). Per pixel: the sun position at
those two times on the reference date (15 July north, 15 January south), slope and aspect at 90 m from Copernicus
GLO-30, relative illumination R = cos i / cos theta_z, drift strength P1r = R(late) - R(early) and exposure
= P1r x A. Summaries at 1 km over forest (Hansen tree cover 2000 >= 30 %).
"""

from __future__ import annotations

import math

import ee

from .geometry import REFERENCE_DOY, solar_constants

L5 = "LANDSAT/LT05/C02/T1_L2"
DEM = "COPERNICUS/DEM/GLO30"
MERIT = "MERIT/DEM/v1_0_3"  # native 3 arc-seconds, vegetation bias removed
HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"
GRID_90M = [1 / 1200, 0, -180, 0, -1 / 1200, 90]  # 3 arc-seconds
GRID_1KM = [1 / 120, 0, -180, 0, -1 / 120, 90]  # 30 arc-seconds
SHARE_THRESHOLD = 0.05
PROPS = ["WRS_PATH", "WRS_ROW", "DATE_ACQUIRED", "SCENE_CENTER_TIME", "CLOUD_COVER", "CLOUD_COVER_LAND",
         "SUN_AZIMUTH", "SUN_ELEVATION"]  # fmt: skip


def metadata(region: ee.Geometry | None, start="1990-01-01", end="2012-01-01") -> ee.FeatureCollection:
    """One feature per Landsat 5 scene: metadata properties only (no geometry operation, no pixels).

    Path/row positions come from the WRS-2 polygons (notebook 06), not from the scenes.
    """
    col = ee.ImageCollection(L5).filterDate(start, end)
    if region is not None:
        col = col.filterBounds(region)
    return ee.FeatureCollection(col.map(lambda img: ee.Feature(None, img.toDictionary(PROPS)).set(
        "id", img.get("system:index"))))  # fmt: skip


def terrain_90m(source: str = "glo30") -> ee.Image:
    """Slope and aspect (degrees, aspect from true north) at 3 arc-seconds.

    ``glo30``: GLO-30 averaged to the 3 arc-second grid. ``merit``: MERIT DEM on its native 3 arc-second grid (half a
    pixel off GRID_90M; the exposure image is resampled to GRID_90M at the end).
    """
    if source == "merit":
        dem = ee.Image(MERIT).select("dem")
        return ee.Terrain.slope(dem).addBands(ee.Terrain.aspect(dem)).rename(["slope", "aspect"])
    col = ee.ImageCollection(DEM).select("DEM")
    dem = col.mosaic().setDefaultProjection(col.first().projection())
    dem90 = dem.reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject("EPSG:4326", GRID_90M)
    return ee.Terrain.slope(dem90).addBands(ee.Terrain.aspect(dem90)).rename(["slope", "aspect"])


def forest_90m() -> ee.Image:
    """Share of 30 m Hansen pixels with tree cover 2000 >= 30 %, on the 3 arc-second grid."""
    tc = ee.Image(HANSEN).select("treecover2000").gte(30)
    return tc.reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject("EPSG:4326", GRID_90M).rename("forest")


def _relative_illumination(utc_hours: float, hemisphere: str, terrain: ee.Image) -> ee.Image:
    decl, eqt = solar_constants(REFERENCE_DOY[hemisphere])
    lonlat = ee.Image.pixelLonLat()
    lat = lonlat.select("latitude").multiply(math.pi / 180)
    # hour angle (degrees) = 15 x UTC hours + longitude + equation of time / 4 - 180
    ha = lonlat.select("longitude").add(15 * utc_hours + eqt / 4 - 180).multiply(math.pi / 180)
    d = math.radians(decl)
    cos_z = lat.sin().multiply(math.sin(d)).add(lat.cos().multiply(math.cos(d)).multiply(ha.cos()))
    sin_z = cos_z.pow(2).multiply(-1).add(1).sqrt()
    # ee.Image.atan2: this image is x, the argument is y (x.atan2(y)); azimuth = atan2(sin ha, cos ha sin lat - tan d cos lat)
    az = ha.cos().multiply(lat.sin()).subtract(lat.cos().multiply(math.tan(d))).atan2(ha.sin()).add(math.pi)
    s = terrain.select("slope").multiply(math.pi / 180)
    a = terrain.select("aspect").multiply(math.pi / 180)
    cos_i = cos_z.multiply(s.cos()).add(sin_z.multiply(s.sin()).multiply(az.subtract(a).cos()))
    return cos_i.divide(cos_z)


def exposure_90m(pathrows: list[dict], terrain: ee.Image | None = None) -> ee.Image:
    """Mean over overlapping path/rows of P1r and of exposure = P1r x A, on the 90 m grid.

    ``pathrows``: dicts with path, row, early_utc_h, late_utc_h, availability, lat (scene centre latitude).
    """
    terrain = terrain_90m() if terrain is None else terrain
    images = []
    for pr in pathrows:
        hemi = "north" if pr["lat"] >= 0 else "south"
        foot = (ee.ImageCollection(L5).filter(ee.Filter.eq("WRS_PATH", pr["path"]))
                .filter(ee.Filter.eq("WRS_ROW", pr["row"])).first().geometry())  # fmt: skip
        p1r = _relative_illumination(pr["late_utc_h"], hemi, terrain).subtract(
            _relative_illumination(pr["early_utc_h"], hemi, terrain))  # fmt: skip
        images.append(p1r.addBands(p1r.multiply(pr["availability"])).addBands(ee.Image.constant(pr["availability"]))
                      .rename(["p1r", "exposure", "availability"]).toFloat().clip(foot))  # fmt: skip
    return ee.ImageCollection(images).mean().addBands(terrain).reproject("EPSG:4326", GRID_90M)


def forest_90m_pyramid() -> ee.Image:
    """Hansen tree cover 2000 read at 90 m from its pyramid (mean of the coarser level), >= 30 % = forest."""
    return ee.Image(HANSEN).select("treecover2000").reproject("EPSG:4326", GRID_90M).gte(30).rename("forest")


def painted_parameters(pathrows: list[dict]) -> ee.Image:
    """early/late UTC hours, availability and assessable flag painted from path/row footprints, one per pixel.

    Path/rows that fail the availability rule are painted first, so an assessable path/row overwrites them.
    """
    order = sorted(pathrows, key=lambda p: bool(p["assessable"]))
    feats = []
    for p in order:
        foot = (ee.ImageCollection(L5).filter(ee.Filter.eq("WRS_PATH", p["path"]))
                .filter(ee.Filter.eq("WRS_ROW", p["row"])).first().geometry())  # fmt: skip
        feats.append(ee.Feature(foot, {"early": p["early_utc_h"], "late": p["late_utc_h"],
                                       "availability": p["availability"] if p["assessable"] else 0,
                                       "assessable": 1 if p["assessable"] else 0}))  # fmt: skip
    fc = ee.FeatureCollection(feats)
    bands = [ee.Image().float().paint(fc, name).rename(name) for name in ("early", "late", "availability", "assessable")]
    return ee.Image.cat(bands)


def _relative_illumination_img(utc_hours: ee.Image, terrain: ee.Image) -> ee.Image:
    """As _relative_illumination, with the UTC hour as an image and the hemisphere chosen per pixel."""
    lonlat = ee.Image.pixelLonLat()
    lat_deg = lonlat.select("latitude")
    lat = lat_deg.multiply(math.pi / 180)
    north, south = solar_constants(REFERENCE_DOY["north"]), solar_constants(REFERENCE_DOY["south"])
    decl = ee.Image.constant(math.radians(south[0])).where(lat_deg.gte(0), math.radians(north[0]))
    eqt = ee.Image.constant(south[1]).where(lat_deg.gte(0), north[1])
    ha = lonlat.select("longitude").add(utc_hours.multiply(15)).add(eqt.divide(4)).subtract(180).multiply(math.pi / 180)
    cos_z = lat.sin().multiply(decl.sin()).add(lat.cos().multiply(decl.cos()).multiply(ha.cos()))
    sin_z = cos_z.pow(2).multiply(-1).add(1).sqrt()
    # ee.Image.atan2: this image is x, the argument is y
    az = ha.cos().multiply(lat.sin()).subtract(lat.cos().multiply(decl.tan())).atan2(ha.sin()).add(math.pi)
    s = terrain.select("slope").multiply(math.pi / 180)
    a = terrain.select("aspect").multiply(math.pi / 180)
    cos_i = cos_z.multiply(s.cos()).add(sin_z.multiply(s.sin()).multiply(az.subtract(a).cos()))
    return cos_i.divide(cos_z)


def exposure_90m_painted(pathrows: list[dict], mask90: ee.Image, dem: str = "merit") -> ee.Image:
    """Cheaper design: one path/row per pixel, mask applied to the DEM before the terrain step, MERIT by default.

    ``mask90``: 1 where exposure is wanted (mountain forest). The DEM is kept one cell beyond the mask so that slopes
    at the mask edge use real neighbours.
    """
    par = painted_parameters(pathrows)
    keep = mask90.unmask(0).focalMax(1, "square", "pixels").selfMask()
    if dem == "merit":
        elev = ee.Image(MERIT).select("dem").updateMask(keep)
    else:
        col = ee.ImageCollection(DEM).select("DEM")
        elev = (col.mosaic().setDefaultProjection(col.first().projection())
                .reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject("EPSG:4326", GRID_90M).updateMask(keep))  # fmt: skip
    terrain = ee.Terrain.slope(elev).addBands(ee.Terrain.aspect(elev)).rename(["slope", "aspect"])
    p1r = _relative_illumination_img(par.select("late"), terrain).subtract(
        _relative_illumination_img(par.select("early"), terrain))  # fmt: skip
    out = ee.Image.cat([p1r.rename("p1r"), p1r.multiply(par.select("availability")).rename("exposure"),
                        par.select("availability"), par.select("assessable")])  # fmt: skip
    return out.updateMask(mask90.unmask(0)).toFloat().reproject("EPSG:4326", GRID_90M)


def summaries_1km_masked(exp90: ee.Image, forest90: ee.Image) -> ee.Image:
    """1 km summaries for the cheaper design: as summaries_1km, plus the forest share outside assessable path/rows."""
    f = forest90.unmask(0)
    e = exp90.select("exposure").unmask(0)
    ok = exp90.select("assessable").unmask(0)
    parts = ee.Image.cat([
        f.rename("forest_share"), f.multiply(ok).rename("f_ok"),
        e.multiply(f).multiply(ok).rename("e_f"), e.abs().multiply(f).multiply(ok).rename("abs_f"),
        e.gt(SHARE_THRESHOLD).multiply(f).multiply(ok).rename("pos_f"),
        e.lt(-SHARE_THRESHOLD).multiply(f).multiply(ok).rename("neg_f"),
    ])  # fmt: skip
    agg = parts.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject("EPSG:4326", GRID_1KM)
    fs, fok = agg.select("forest_share"), agg.select("f_ok")
    out = ee.Image.cat([
        fs, fs.subtract(fok).rename("forest_share_not_assessable"),
        agg.select("e_f").divide(fok).rename("exposure_mean"),
        agg.select("abs_f").divide(fok).rename("exposure_abs_mean"),
        agg.select("pos_f").divide(fok).rename("share_above_005"),
        agg.select("neg_f").divide(fok).rename("share_below_m005"),
    ])  # fmt: skip
    return out.updateMask(fs.gt(0)).toFloat()


def summaries_1km(exp90: ee.Image, forest90: ee.Image | None = None) -> ee.Image:
    """1 km means over forest: exposure, |exposure|, P1r, shares above +0.05 and below -0.05, forest share, A."""
    forest90 = forest_90m() if forest90 is None else forest90
    f = forest90.gte(0.5).unmask(0)
    e = exposure90 = exp90.select("exposure")
    parts = ee.Image.cat([
        f.rename("forest_share"),
        e.multiply(f).rename("e_f"), e.abs().multiply(f).rename("abs_f"),
        exp90.select("p1r").multiply(f).rename("p_f"),
        e.gt(SHARE_THRESHOLD).multiply(f).rename("pos_f"), e.lt(-SHARE_THRESHOLD).multiply(f).rename("neg_f"),
        exp90.select("availability").rename("availability"),
    ]).updateMask(exposure90.mask())  # fmt: skip
    agg = parts.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject("EPSG:4326", GRID_1KM)
    fs = agg.select("forest_share")
    out = ee.Image.cat([
        fs,
        agg.select("e_f").divide(fs).rename("exposure_mean"),
        agg.select("abs_f").divide(fs).rename("exposure_abs_mean"),
        agg.select("p_f").divide(fs).rename("p1r_mean"),
        agg.select("pos_f").divide(fs).rename("share_above_005"),
        agg.select("neg_f").divide(fs).rename("share_below_m005"),
        agg.select("availability"),
    ])  # fmt: skip
    return out.updateMask(fs.gt(0)).toFloat()

"""Landsat point tables of the nine test tiles, as Google Earth Engine batch exports.

What it produces (per tile, in Datasets/03_analysis_ready/tile_points/<tile>/ unless POINT_TABLES_DIR is set):
- the fixed sample points: an Earth Engine asset and the static point table <tile>_v2_static_points.csv (written to the
  Google Drive folder topocorr_exports; copy it into the tile folder);
- the scene lookups lookup_tm.json (Landsat 5/7, 1990-2012) and lookup_oli.json (Landsat 8-9, 2013-2025): image index,
  scene id, acquisition time and sun angles;
- tile.json: the tile's Landsat pixel grid and hill-shadow search distance;
- one image table per sensor family and year (<tile>_v2_<family>_<year>.csv on Drive; copy them into
  <tile>/exports/), which local_models.py turns into table_<family>.npz.
Used by: the tile analyses in notebooks 01, 02, 04, 14-16, 18 and 20-31, behind Figs. 1, 3, 4 and 6 and Tables 1 and
3-5 of the paper.

    python point_tables.py <tile> points          fixed points -> asset + static table (Drive)
    python point_tables.py <tile> lookup:tm       scene lookup of a sensor family (tm or oli), local JSON
    python point_tables.py <tile> images:tm       one table export per year (skips years already submitted)
    python point_tables.py <tile> status          task states and EECU per task
    python point_tables.py all                    points of every tile, then each tile's tm and oli tables

Points: 500 per stratum (ESA WorldCover x Hansen tree cover 2000 density class x slope class 5-25, 25-40, 40-60
degrees, coded as topocorr.model.strata_image with "worldcover-density"), plus 500 flat points (slope < 2 degrees,
any land cover except water and snow; stratum 9) for the flat control; seed 42; points on Landsat pixel centres.
Image tables (one row per clear point and image): t (image index), pid, tc_flag and the six surface-reflectance bands
as native Collection 2 integers (reflectance = DN x 2.75e-5 - 0.2); cloud and cloud shadow buffered by 3 pixels;
masked rows dropped.

Earth Engine project: environment variable EE_PROJECT. The tables of the paper were exported on 2026-11-12 with
topocorr at commit f4eede5, whose sensors, masks, terrain and strata code is the same as in topocorr 0.1.0.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import ee

import topocorr
from topocorr.model import HANSEN, SLOPE_CLASSES, WORLDCOVER, strata_image
from topocorr.sensors import BANDS, SENSORS
from topocorr.terrain import terrain

ROOT = Path(__file__).resolve().parents[2]
POINTS = Path(os.environ.get("POINT_TABLES_DIR", ROOT / "Datasets" / "03_analysis_ready" / "tile_points"))
FOLDER = "topocorr_exports"  # Google Drive folder of the exports
VERSION = "v2"  # points at Landsat pixel centres (scene grid), per-tile hill-shadow search
HALF = 12000.0  # half side of the 24 x 24 km tile (m)

TILES = {  # name: (lat, lon, WRS path, row, max scene cloud cover %)
    "kalam": (35.525, 72.574, 151, 35, 40),
    "ghandruk": (28.38, 83.82, 142, 40, 40),
    "centovalli": (46.18, 8.62, 194, 28, 40),
    "hj_andrews": (44.22, -122.20, 45, 29, 40),
    "tapanti": (9.7753, -83.7576, 15, 53, 70),
    "aizu": (37.025, 139.456, 108, 34, 70),
    "huilohuilo": (-39.87, -71.95, 232, 88, 40),
    "haast": (-43.95, 169.20, 75, 91, 40),
    "podocarpus": (-4.10, -79.10, 10, 63, 70),
}
FAMILIES = {"oli": (("L8", "L9"), "2013-04-01", "2026-01-01"),
            "tm": (("L5", "L7"), "1990-01-01", "2013-01-01")}  # fmt: skip


def project():
    return os.environ["EE_PROJECT"]


def asset_root():
    return f"projects/{project()}/assets/topocorr"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tile_geometry(name):
    lat, lon = TILES[name][:2]
    zone = int((lon + 180) // 6) + 1
    crs = f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"
    x, y = ee.Geometry.Point([lon, lat]).transform(crs, 1).coordinates().getInfo()
    x, y = round(x / 30) * 30, round(y / 30) * 30
    geom = ee.Geometry.Rectangle([x - HALF, y - HALF, x + HALF, y + HALF], ee.Projection(crs), False)
    return crs, geom


def cache_dir(name):
    d = POINTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def tasks_file(name):
    return cache_dir(name) / f"tasks_{VERSION}.json"


def scene_projection(name):
    """The tile's Landsat pixel grid: projection of its first Landsat 8-9 scene (cached in tile.json)."""
    f = cache_dir(name) / "tile.json"
    info = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if "crs" not in info:
        first = ee.Image(raw_images(name, "oli").first())
        p = first.select(SENSORS["L8"].native_bands[3]).projection().getInfo()
        info.update({"crs": p["crs"], "transform": p["transform"]})
        f.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info["crs"], info["transform"]


def tile_shadow_search(name):
    """Hill-shadow search for the tile from its relief and largest solar zenith (both families)."""
    f = cache_dir(name) / "tile.json"
    info = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if "shadow_search" not in info:
        from topocorr.masking import shadow_search

        zmax = 0.0
        for family in FAMILIES:
            lf = cache_dir(name) / f"lookup_{family}.json"
            lookup = json.loads(lf.read_text(encoding="utf-8")) if lf.exists() else step_lookup(name, family)
            zmax = max([zmax] + [im["zenith"] for im in lookup["images"]])
        _, geom = tile_geometry(name)
        info = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        info.update({"max_zenith": zmax, "shadow_search": shadow_search(geom, zmax)})
        f.write_text(json.dumps(info, indent=1), encoding="utf-8")
        log(f"{name}: max zenith {zmax:.1f}, shadow search {info['shadow_search']} px")
    return int(info["shadow_search"])


def load_tasks(name):
    f = tasks_file(name)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_tasks(name, tasks):
    tasks_file(name).write_text(json.dumps(tasks, indent=1), encoding="utf-8")


def ensure_folder(path):
    try:
        ee.data.getAsset(path)
    except ee.EEException:
        ee.data.createAsset({"type": "FOLDER"}, path)


def step_points(name, per_stratum=500, seed=42):
    tasks = load_tasks(name)
    if "points" in tasks:
        return log(f"{name}: points already submitted")
    _, geom = tile_geometry(name)
    crs, transform = scene_projection(name)
    grid = ee.Projection(crs, transform)  # Landsat pixel grid: points fall on pixel centres
    tile_shadow_search(name)
    ter = terrain("glo30", grid)
    slope = ter.select("slope")
    stratum = strata_image("worldcover-density", slope, SLOPE_CLASSES)
    model_pixels = slope.gte(SLOPE_CLASSES[0]).And(slope.lte(SLOPE_CLASSES[-1])).And(stratum.gt(0))
    wc = ee.Image(WORLDCOVER).select("Map")
    flat = slope.lt(2).And(wc.neq(80)).And(wc.neq(70))
    code = stratum.where(model_pixels.Not(), 0).where(flat, 9).rename("stratum")
    attrs = ee.Image.cat([
        code, ter.select(["slope", "aspect", "elevation"]),
        ee.Image(HANSEN).select(["treecover2000", "loss"]).unmask(0), wc.rename("worldcover"),
    ]).updateMask(code.gt(0))  # fmt: skip
    points = attrs.stratifiedSample(
        numPoints=per_stratum, classBand="stratum", region=geom, scale=30, projection=grid,
        seed=seed, geometries=True, tileScale=4,
    )  # fmt: skip
    points = ee.FeatureCollection(points.toList(1e6).zip(ee.List.sequence(0, points.size().subtract(1)))
                                  .map(lambda p: ee.Feature(ee.List(p).get(0)).set("pid", ee.List(p).get(1))))  # fmt: skip
    ensure_folder(asset_root())
    asset = f"{asset_root()}/points_{name}_{VERSION}"
    t1 = ee.batch.Export.table.toAsset(collection=points, description=f"topocorr_points_{name}_{VERSION}",
                                       assetId=asset)  # fmt: skip
    t1.start()
    with_lonlat = points.map(lambda f: f.set({
        "lon": f.geometry().transform("EPSG:4326", 1).coordinates().get(0),
        "lat": f.geometry().transform("EPSG:4326", 1).coordinates().get(1)}))  # fmt: skip
    t2 = ee.batch.Export.table.toDrive(
        collection=with_lonlat, description=f"topocorr_static_{name}_{VERSION}", folder=FOLDER,
        fileNamePrefix=f"{name}_{VERSION}_static_points", fileFormat="CSV",
        selectors=["pid", "lon", "lat", "stratum", "slope", "aspect", "elevation",
                   "treecover2000", "loss", "worldcover"],
    )  # fmt: skip
    t2.start()
    tasks["points"] = {"id": t1.id, "asset": asset}
    tasks["static"] = {"id": t2.id}
    save_tasks(name, tasks)
    log(f"{name}: points -> {asset} (task {t1.id}), static table (task {t2.id})")


def raw_images(name, family):
    _, geom = tile_geometry(name)
    path, row, cloud = TILES[name][2:5]
    sensors, start, end = FAMILIES[family]
    out = None
    for s in sensors:
        col = (ee.ImageCollection(SENSORS[s].collection).filterBounds(geom).filterDate(start, end)
               .filter(ee.Filter.eq("WRS_PATH", path)).filter(ee.Filter.eq("WRS_ROW", row))
               .filter(ee.Filter.lte("CLOUD_COVER", cloud))
               .map(lambda im, s=s: im.set("tc_sensor_name", s)))  # fmt: skip
        out = col if out is None else out.merge(col)
    return out.sort("system:time_start")


def step_lookup(name, family="oli"):
    raw = raw_images(name, family)
    info = raw.toList(2000).map(lambda im: ee.Dictionary({
        "scene": ee.Image(im).get("LANDSAT_PRODUCT_ID"), "index": ee.Image(im).get("system:index"),
        "time": ee.Image(im).get("system:time_start"),
        "zenith": ee.Number(90).subtract(ee.Image(im).get("SUN_ELEVATION")),
        "azimuth": ee.Image(im).get("SUN_AZIMUTH"), "sensor": ee.Image(im).get("tc_sensor_name"),
    })).getInfo()  # fmt: skip
    lookup = {"tile": name, "family": family, "bands": list(BANDS),
              "reflectance": "DN * 2.75e-5 - 0.2 (Landsat Collection 2 Level 2 surface reflectance)",
              "images": [{"t": t, **d} for t, d in enumerate(info)]}  # fmt: skip
    (cache_dir(name) / f"lookup_{family}.json").write_text(json.dumps(lookup, indent=1), encoding="utf-8")
    log(f"{name}: lookup with {len(info)} {family} images")
    return lookup


def image_table(name, family, year, lookup):
    tasks = load_tasks(name)
    points = ee.FeatureCollection(tasks["points"]["asset"])
    index_of = ee.Dictionary({im["index"]: im["t"] for im in lookup["images"]})
    search = tile_shadow_search(name)
    raw = raw_images(name, family).filterDate(f"{year}-01-01", f"{year + 1}-01-01")

    def one(im):
        im = ee.Image(im)
        native = ee.Algorithms.If(
            ee.List(["L8", "L9"]).contains(im.get("tc_sensor_name")),
            im.select(SENSORS["L8"].native_bands, list(BANDS)),
            im.select(SENSORS["L5"].native_bands, list(BANDS)),
        )
        sensor = ee.String(im.get("tc_sensor_name"))
        prepared = ee.Image(ee.Algorithms.If(
            sensor.equals("L8"), topocorr.sensors.prepare(im, "L8"),
            ee.Algorithms.If(sensor.equals("L9"), topocorr.sensors.prepare(im, "L9"),
                             ee.Algorithms.If(sensor.equals("L7"), topocorr.sensors.prepare(im, "L7"),
                                              topocorr.sensors.prepare(im, "L5")))))  # fmt: skip
        values = ee.Image(native).updateMask(prepared.select("nir").mask()).toInt32()
        flag = topocorr.masks(prepared, shadow_search=search).select("tc_flag")
        # Each image in its own projection: the points sit on its pixel centres.
        own = ee.Image(native).select("nir").projection()
        table = values.addBands(flag).reduceRegions(points, ee.Reducer.first(), None, own)
        t = index_of.get(im.get("system:index"))
        return table.filter(ee.Filter.notNull(["nir"])).map(lambda f: f.set("t", t))

    return raw.map(one).flatten()


def step_images(name, family="oli"):
    tasks = load_tasks(name)
    if "points" not in tasks:
        raise SystemExit("run the points step first")
    lookup_file = cache_dir(name) / f"lookup_{family}.json"
    lookup = json.loads(lookup_file.read_text(encoding="utf-8")) if lookup_file.exists() else step_lookup(name, family)
    years = sorted({time.gmtime(im["time"] / 1000).tm_year for im in lookup["images"]})
    for year in years:
        key = f"{family}_{year}"
        if key in tasks and tasks[key].get("state") not in ("FAILED", "CANCELLED"):
            continue
        task = ee.batch.Export.table.toDrive(
            collection=image_table(name, family, year, lookup),
            description=f"topocorr_{name}_{VERSION}_{family}_{year}", folder=FOLDER,
            fileNamePrefix=f"{name}_{VERSION}_{family}_{year}", fileFormat="CSV",
            selectors=["t", "pid", "tc_flag", *BANDS],
        )  # fmt: skip
        task.start()
        tasks[key] = {"id": task.id, "state": "SUBMITTED"}
        save_tasks(name, tasks)
        log(f"{name}: {key} -> task {task.id}")


def step_status(name):
    tasks = load_tasks(name)
    total = 0.0
    for key, t in tasks.items():
        op = ee.data.getOperation(f"projects/{project()}/operations/{t['id']}")
        meta = op.get("metadata", {})
        t["state"] = meta.get("state", "?")
        t["eecu_seconds"] = float(meta.get("batchEecuUsageSeconds", 0) or 0)
        total += t["eecu_seconds"]
        log(f"{name} {key:12s} {t['state']:10s} {t['eecu_seconds'] / 3600:.4f} EECU-h")
    save_tasks(name, tasks)
    log(f"{name}: total {total / 3600:.3f} EECU-h over {len(tasks)} tasks")
    return total


STEPS = {"points": step_points, "lookup": step_lookup, "images": step_images, "status": step_status}


def wait_for_points(name, poll=20, limit=1800):
    """Block until the tile's point asset task has finished (needed before its image tables)."""
    tasks = load_tasks(name)
    start = time.time()
    while time.time() - start < limit:
        op = ee.data.getOperation(f"projects/{project()}/operations/{tasks['points']['id']}")
        state = op.get("metadata", {}).get("state")
        if state == "SUCCEEDED":
            return
        if state in ("FAILED", "CANCELLED"):
            raise SystemExit(f"{name}: points task {state}")
        time.sleep(poll)
    raise SystemExit(f"{name}: points task still running after {limit} s")


def submit_all(names):
    """Points for every tile first, then each tile's Landsat 8-9 and Landsat 5/7 tables once its points exist."""
    for name in names:
        step_points(name)
    for name in names:
        wait_for_points(name)
        for family in ("oli", "tm"):
            step_images(name, family)


if __name__ == "__main__":
    ee.Initialize(project=project())
    tile, *steps = sys.argv[1:]
    if tile == "all":
        submit_all(list(TILES))
        sys.exit()
    if tile not in TILES:
        raise SystemExit(f"unknown tile {tile!r}; tiles: {', '.join(TILES)}")
    for s in steps:
        name, _, family = s.partition(":")
        if family:
            STEPS[name](tile, family)
        else:
            STEPS[name](tile)

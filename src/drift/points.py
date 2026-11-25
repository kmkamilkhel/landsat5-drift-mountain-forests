"""Load the nine tiles' Landsat 5/7 point tables (fixed forest points, scene sun angles, reflectance)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from topocorr.flags import EXCLUDED

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
TILES = {  # name: (latitude, longitude) of the tile centre
    "kalam": (35.525, 72.574),
    "ghandruk": (28.38, 83.82),
    "centovalli": (46.18, 8.62),
    "hj_andrews": (44.22, -122.20),
    "tapanti": (9.7753, -83.7576),
    "aizu": (37.025, 139.456),
    "huilohuilo": (-39.87, -71.95),
    "haast": (-43.95, 169.20),
    "podocarpus": (-4.10, -79.10),
}
MID_LATITUDE_TESTABLE = ("kalam", "ghandruk", "centovalli", "hj_andrews", "aizu", "huilohuilo")
NEAR_EQUATOR = ("tapanti", "podocarpus")
FOREST_GROUPS = (10, 11, 12, 13)  # stratum // 10: WorldCover tree cover by canopy density class


def load(folder: Path, tile: str) -> dict:
    """Return points, images, reflectance (time x point) and the usable mask of one tile."""
    d = Path(folder) / tile
    lookup = json.loads((d / "lookup_tm.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((d / f"{tile}_v2_static_points.csv").open(encoding="utf-8")))
    rows.sort(key=lambda r: int(float(r["pid"])))
    keys = ("pid", "lon", "lat", "stratum", "slope", "aspect", "elevation", "treecover2000", "loss", "worldcover")
    pts = {k: np.array([float(r[k]) for r in rows]) for k in keys}
    arrays = dict(np.load(d / "table_tm.npz"))
    images = lookup["images"]
    if arrays["nir"].shape != (len(images), len(rows)):
        raise ValueError(f"{tile}: table shape {arrays['nir'].shape} does not match {len(images)} x {len(rows)}")
    flag = arrays["flag"].astype(int)
    present = flag >= 0
    usable = present & ((np.where(present, flag, 0) & EXCLUDED) == 0) & np.isfinite(arrays["nir"])
    time_ms = np.array([im["time"] for im in images], dtype=float)
    return {
        "tile": tile,
        "pts": pts,
        "images": images,
        "sensor": np.array([im["sensor"] for im in images]),
        "zen": np.array([im["zenith"] for im in images], dtype=float),
        "azi": np.array([im["azimuth"] for im in images], dtype=float),
        "time_ms": time_ms,
        "years": time_ms / 1000 / 86400 / 365.25 + 1970,
        "data": {b: arrays[b] for b in BANDS},
        "usable": usable,
    }


def stable_forest(pts: dict) -> np.ndarray:
    """Stable forest points: WorldCover tree strata and no Hansen loss."""
    return np.isin(pts["stratum"].astype(int) // 10, FOREST_GROUPS) & (pts["loss"] == 0)

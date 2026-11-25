"""Clip squares for the global run: the squares of a regular lon/lat grid that touch a GMBA polygon."""

from __future__ import annotations

import math

import numpy as np
import shapely
from rasterio import features, transform

R_KM = 6371.0088


def clip_squares(gmba, box, size: float = 0.25):
    """Union of the ``size``-degree squares inside ``box`` [west, south, east, north] that touch a GMBA polygon
    (``gmba``: GeoDataFrame in EPSG:4326, the polygons as uploaded), and the squares' area in km2 (None and 0.0 if
    no square). Every 1 km cell touched by GMBA lies in one of these squares."""
    w, s, e, n = box
    cols, rows = round((e - w) / size), round((n - s) / size)
    tr = transform.from_origin(w, n, size, size)
    geoms = [g for g in gmba.clip(shapely.box(w, s, e, n)).geometry if not g.is_empty]
    if not geoms:
        return None, 0.0
    m = features.rasterize(geoms, (rows, cols), transform=tr, all_touched=True, dtype="uint8")
    polys = [shapely.geometry.shape(g) for g, v in features.shapes(m, mask=m == 1, transform=tr)]
    top = n - np.arange(rows) * size
    row_km2 = R_KM**2 * math.radians(size) * (np.sin(np.radians(top)) - np.sin(np.radians(top - size)))
    return (shapely.union_all(polys) if polys else None), float((m * row_km2[:, None]).sum())

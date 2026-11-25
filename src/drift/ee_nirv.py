"""Forest NIRv level for converting exposure into an expected NIRv artefact.

Median NIRv = NDVI x NIR over 2001-2011 (MODIS within the Landsat 5 era) in the main Landsat 5 season, on the 1 km
grid of the exposure summaries.
- ``mcd43a4``: MODIS/061/MCD43A4 NBAR (463 m, daily), every 8th day, full BRDF inversion (mandatory quality 0) in
  bands 1 (red) and 2 (NIR); averaged to 1 km.
- ``mod13a3``: MODIS/061/MOD13A3 (1 km, monthly; view-angle constrained composites, not NBAR), SummaryQA <= 1.
"""

from __future__ import annotations

import datetime as dt

import ee

from .ee_exposure import GRID_1KM

YEARS = (2001, 2011)


def _season_days(months: list[int], step: int = 8) -> list[str]:
    """MCD43A4 image ids (YYYY_MM_DD) every ``step`` days within ``months`` of 2001-2011."""
    ids = []
    for year in range(YEARS[0], YEARS[1] + 1):
        day = dt.date(year, 1, 1)
        while day.year == year:
            if day.month in months:
                ids.append(day.strftime("%Y_%m_%d"))
            day += dt.timedelta(days=step)
    return ids


def mcd43a4(months: list[int], step: int = 8) -> ee.Image:
    col = ee.ImageCollection("MODIS/061/MCD43A4").filter(ee.Filter.inList("system:index", _season_days(months, step)))

    def nirv(img):
        good = (img.select("BRDF_Albedo_Band_Mandatory_Quality_Band1").eq(0)
                .And(img.select("BRDF_Albedo_Band_Mandatory_Quality_Band2").eq(0)))  # fmt: skip
        red = img.select("Nadir_Reflectance_Band1").multiply(1e-4)
        nir = img.select("Nadir_Reflectance_Band2").multiply(1e-4)
        return nir.subtract(red).divide(nir.add(red)).multiply(nir).rename("nirv").updateMask(good)

    proj = ee.Image(col.first()).select("Nadir_Reflectance_Band1").projection()
    med = col.map(nirv).median().setDefaultProjection(proj)
    return med.reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject("EPSG:4326", GRID_1KM).rename("nirv_mcd43a4")


def mod13a3(months: list[int]) -> ee.Image:
    in_season = ee.Filter.Or(*[ee.Filter.calendarRange(m, m, "month") for m in months])
    col = (ee.ImageCollection("MODIS/061/MOD13A3").filterDate(f"{YEARS[0]}-01-01", f"{YEARS[1] + 1}-01-01")
           .filter(in_season))  # fmt: skip

    def nirv(img):
        good = img.select("SummaryQA").lte(1)
        return (img.select("NDVI").multiply(1e-4).multiply(img.select("sur_refl_b02").multiply(1e-4))
                .rename("nirv").updateMask(good))  # fmt: skip

    proj = ee.Image(col.first()).select("NDVI").projection()
    med = col.map(nirv).median().setDefaultProjection(proj)
    return med.reduceResolution(ee.Reducer.mean(), maxPixels=16).reproject("EPSG:4326", GRID_1KM).rename("nirv_mod13a3")


def mod13a3_monthly() -> ee.Image:
    """Twelve bands nirv_m01..nirv_m12: median NIRv of each calendar month over 2001-2011 (MOD13A3, 1 km)."""
    col = ee.ImageCollection("MODIS/061/MOD13A3").filterDate(f"{YEARS[0]}-01-01", f"{YEARS[1] + 1}-01-01")
    proj = ee.Image(col.first()).select("NDVI").projection()
    bands = []
    for m in range(1, 13):
        sub = col.filter(ee.Filter.calendarRange(m, m, "month"))
        med = sub.map(lambda img: img.select("NDVI").multiply(1e-4).multiply(img.select("sur_refl_b02").multiply(1e-4))
                      .updateMask(img.select("SummaryQA").lte(1))).median()  # fmt: skip
        bands.append(med.setDefaultProjection(proj).reproject("EPSG:4326", GRID_1KM).rename(f"nirv_m{m:02d}"))
    return ee.Image.cat(bands)

# Data dictionary: Landsat 5 drift exposure of Asian mountain forest (1 km)

Product of the paper "Landsat 5 orbit drift creates opposite false vegetation trends on west- and east-facing mountain
forest slopes" (Sections 2.3, 3.1, 3.2 and 3.4 of the paper).

## Files

| File | Content |
|---|---|
| `exposure_asia_1km.tif` | 13 bands, the 1 km summaries below |
| `expected_nirv_artefact_asia_1km.tif` | 4 bands, the expected NIRv artefact of Eq. (6) per 1 km cell |
| `exposure_asia_1km_batch.tif` | processing batch of each cell: 1 = north of 21° N and 60-105° E, 2 = the rest |

## Grid

- **Format:** GeoTIFF, float32 (the batch file uint8).
- **Projection and grid:** EPSG:4326, 1/120° (about 0.9 km) cells; extent 25-105° E, 11° S-45° N.
- **No data:** NaN, used for cells without mountain forest.
- **Mountains:** GMBA Mountain Inventory v2.0, standard version.
- **Forest:** Hansen tree cover in 2000 of at least 10 % (bands marked "≥ 30 %": at least 30 %).
- **Computation:** each cell summarises the 90 m pixels of MERIT DEM terrain that fall in it.

## Forest not assessed

Exposure is computed only for **assessed forest**. Forest is not assessed in three cases:

- **Sun on both sides of the east-west line:** at least 5 % of the path/row's usable Landsat 5 scenes have the sun north and at
  least 5 % south of the east-west line. The stack correction is unreliable there. A later overpass still brightens
  west- and darkens east-facing slopes, so this forest is probably also exposed (paper Section 5.3).
- **Too few scenes:** fewer than three of the five periods 1990-1994, 1995-1999, 2000-2002, 2003-2007 and 2008-2011 have
  five or more usable scenes.
- **No terrain or overpass parameters:** the pixel has no MERIT terrain value or no path/row parameters.

In a cell with no assessed forest, the exposure bands are 0, not no data. Use the three flag bands to tell forest that
was not assessed from assessed forest with zero exposure. The three flags can overlap: forest in a path/row without
parameters is flagged both as too few scenes and as no terrain or overpass parameters.

## Bands of `exposure_asia_1km.tif`

| # | Band (deposited name) | Meaning | Unit |
|---|---|---|---|
| 1 | `forest_share` | share of the cell that is mountain forest (tree cover ≥ 10 %) | fraction 0-1 |
| 2 | `forest_share_30` | the same for tree cover ≥ 30 % | fraction 0-1 |
| 3 | `forest_share_not_assessed_few_scenes` | share of the cell that is forest not assessed, too few scenes | fraction 0-1 |
| 4 | `forest_share_not_assessed_sun_both_sides` | share of the cell that is forest not assessed, sun on both sides of the east-west line | fraction 0-1 |
| 5 | `forest_share_not_assessed_no_terrain` | share of the cell that is forest not assessed, no terrain or overpass parameters | fraction 0-1 |
| 6 | `exposure_mean` | mean exposure *e* (Eq. (5)) of the assessed forest of the cell; 0 where none | dimensionless |
| 7 | `exposure_abs_mean` | mean absolute exposure of the assessed forest; 0 where none | dimensionless |
| 8 | `share_above_005` | share of the assessed forest pixels with *e* > +0.05 | fraction 0-1 |
| 9 | `share_below_m005` | share of the assessed forest pixels with *e* < -0.05 | fraction 0-1 |
| 10 | `exposure_mean_30` | as 6, forest with tree cover ≥ 30 % | dimensionless |
| 11 | `exposure_abs_mean_30` | as 7, forest with tree cover ≥ 30 % | dimensionless |
| 12 | `availability` | availability *A* of the cell's WRS-2 path/row (Eq. (4)) | dimensionless |
| 13 | `nirv_level` | forest NIRv level *N* for Eq. (6): median MOD13A3 v061 NIRv (NDVI × sur_refl_b02, both × 10⁻⁴; SummaryQA 0-1) of 2001-2011, weighted by the months of the path/row's usable Landsat 5 scenes | NIRv |

**Band notes:**
- **Exposure (bands 6-11):** positive where the drift brightens the slope (west-facing slopes at mid-latitudes) and
  negative where it darkens it.
- **Path/row overlaps:** where WRS-2 footprints overlap, an assessed path/row takes precedence over one that is not.
- **Availability (band 12):** in batch 1 the values are 0.22 % above the path/row table of the paper. That batch was
  exported before a correction of midnight overpass times; its exposure is high by the same 0.2 %, below the rounding
  of every reported value.

## Bands of `expected_nirv_artefact_asia_1km.tif`

| # | Band | Meaning | Unit |
|---|---|---|---|
| 1 | `artefact_mean_nirv_per_decade` | expected NIRv trend from the drift alone (Eq. (6)) from `exposure_mean` | NIRv per decade |
| 2 | `artefact_abs_nirv_per_decade` | the same from `exposure_abs_mean` | NIRv per decade |
| 3 | `artefact_abs_low_nirv_per_decade` | band 2 with the lowest *c*(θz) curve of the six test tiles (upper end of the sensitivity range) | NIRv per decade |
| 4 | `artefact_abs_high_nirv_per_decade` | band 2 with the highest *c*(θz) curve (lower end of the sensitivity range) | NIRv per decade |

**How the bands are computed:**
- Eq. (6) is applied to cell means: T = 10 · N · D · e · b_ref / Δt, with b_ref = 1.83 min per year and Δt = 44.3 min.
- D = cos θz / (cos θz + c(θz)), at the mean of the path/row's early and late overpass times on 15 July (northern
  hemisphere) or 15 January (southern).
- The range from the c curves is a sensitivity range, not a confidence interval.
- These bands are 0 where the cell has no assessed forest.

## Regional summaries

The summaries in the paper (Table 6 and the latitude-band table of the Supplement) weight cells by forest area: cell area from latitude times
`forest_share`. Each summary is given twice:
- **over all forest:** forest not assessed counts as zero;
- **over the assessed forest only:** the area is `forest_share` minus the three not-assessed shares.

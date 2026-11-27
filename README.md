# Landsat 5 orbit drift and mountain forest trends

Code and data for the paper "Landsat 5 orbit drift creates opposite false trends on west- and east-facing mountain forest slopes, largest in near-infrared indices" (Kaleem Mehmood and Fahad Shahzad; submitted). The paper shows that the later
overpass of the drifting Landsat 5 created false vegetation trends of opposite sign on west- and east-facing mountain
forest slopes, compares Landsat 5 with Landsat 7 at mid-latitude forest tiles, tests a stack-level topographic
correction, maps drift exposure of Asian mountain forest at 1 km, and predicts the artefact for the settings of
published Landsat trend studies.

Archive (code snapshot and the drift-exposure product): version 1.1.0, https://doi.org/10.5281/zenodo.24598888; all versions:
https://doi.org/10.5281/zenodo.24507255

## Contents

- `notebooks/`: analysis notebooks 01-36, run in the order of their numbers (34 draws the graphical abstract; 35 and
  36 predict the drift artefact for the settings of published studies, with plain-script copies in `scripts/`).
- `src/drift/`: helper module (point tables, path/row parameters, exposure, block resampling, synthetic tests, and
  `xie.py` and `audit.py` for the artefact predicted for published studies).
- `scripts/make_table7.py`: writes the table of published studies (`tables/paper/table7_published_studies.csv`) from
  the results register.
- `scripts/point_tables/`: scripts that extract the Landsat point tables of the nine test tiles in Earth Engine and
  compute the west-minus-east correction tables from them (see How to reproduce).
- `analyses/method-paper/tables/`: the result tables behind every number of the paper; `tables/supplement/` holds the
  Supplementary tables, `tables/scene_inventory/landsat5_scene_inventory.csv.gz` the Landsat 5 scene inventory
  (scene id, date, scene centre time, solar zenith and azimuth, land cloud cover of all 1,564,710 Collection 2 Tier 1
  Level 2 scenes of 1990-2011) from which the overpass times of the exposure map are computed.
- `analyses/method-paper/figures/`: figure files, including the graphical abstract (`drafts/graphical_abstract.*`).
- `analyses/method-paper/exposure_product_data_dictionary.md`: bands of the drift-exposure GeoTIFFs (in the archive).
- `logs/results_register.csv`: every number used in the paper, with its source table and notebook
  (`results_register_history.csv`: values replaced by later runs).
- `tests/`: unit tests (`python -m pytest tests`).

## How to reproduce

1. **Environment.** `conda env create -f environment.yml`, then `conda activate drift-paper` (topocorr 0.1.0 and
   eofigs 0.2.1 from PyPI). Check the installation with `python -m pytest tests`.
2. **Earth Engine project.** Notebooks that use Google Earth Engine read the Cloud project from the environment
   variable `EE_PROJECT`. Authenticate once (`earthengine authenticate`), then set the variable before starting
   Jupyter: `export EE_PROJECT=my-ee-project` (Windows: `set EE_PROJECT=my-ee-project`). Batch exports go to the
   Google Drive folder `topocorr_exports` and are downloaded with rclone through a read-only remote named `gdrive_ee`.
3. **Order.** Run the notebooks in the order of their numbers; the first cell of each notebook describes what it does.
4. **Earth Engine or local.**
   - Earth Engine: 07 (the drift-exposure map, by continent) and 17 (the Ghandruk drift-trend map); 03, 05, 08 and
     10-13 are cost and design tests of the map, kept as a record.
   - Local: 01, 02, 04, 06, 09, 14-16 and 18-36. Notebooks 09, 32 and 34 need only the tables in this repository;
     35 and 36 need the Landsat 5 scene inventory in this repository and the tile point tables and stack models.
5. **Point tables of the test tiles.** `scripts/point_tables/` holds the scripts that made the tile inputs; each
   script's header says what it produces and which figures and tables use it. In order: `point_tables.py` (Earth
   Engine: sample points, scene lookups and yearly image tables, exported to Drive), `local_models.py` (point tables
   as arrays, stack models, block sizes), then `drift_correction.py` and `drift_matched.py` (west-minus-east trends,
   local). Run them from that folder, for example `python point_tables.py kalam points`. The point tables, stack
   models and full-record correction tables of the paper were made on 2026-11-12 with topocorr at commit `f4eede5`
   (github.com/kmkamilkhel/topocorr), whose sensor, mask, terrain, strata and model-fitting code is the same as in
   topocorr 0.1.0; the matched-years tables were made on 2026-11-14 with code identical to 0.1.0. With topocorr 0.1.0
   (pinned in `environment.yml`) the local scripts reproduce the Kalam outputs from its point table.
6. **Inputs.** Input data are not part of the repository; notebooks read them from `Datasets/`. Identifiers and
   licences of the open datasets are in [Data sources](#data-sources).

| Folder under `Datasets/` | Content | Source |
|---|---|---|
| `01_raw/gmba_v2/src/` | GMBA Mountain Inventory v2.0, standard version | download (Data sources) |
| `01_raw/wrs2/src/` | WRS-2 descending path/row polygons | download from USGS (Data sources) |
| `02_processed/gmba/`, `02_processed/wrs2/` | dissolved mountain mask, WRS-2 footprints and centroids | notebook 06; the mask and footprints are uploaded as Earth Engine assets of your project |
| `01_raw/global_run/` | Landsat 5 scene metadata (scene centre time, sun angles, cloud cover) | notebook 07; the same scenes are in `tables/scene_inventory/` (notebook 33 shows the column mapping) |
| `02_processed/exposure_global/` | 1 km exposure batches | notebook 07 |
| `03_analysis_ready/exposure_asia/` | merged Asian exposure product and expected NIRv artefact | notebook 14; the deposited copies are in the archive (renamed flag bands, see the data dictionary) |
| `03_analysis_ready/tile_points/<tile>/` | Landsat 5/7 and 8-9 Collection 2 Level 2 point tables of the nine tiles (fixed forest and flat points, scene lookups with sun angles, reflectance), the tiles' stack models and block sizes | `scripts/point_tables/point_tables.py` (Earth Engine batch exports of 2026-11-12) and `local_models.py` |
| `03_analysis_ready/tile_drift/<tile>/` | west-minus-east trend results of the cross-validated correction runs on these point tables | `scripts/point_tables/drift_correction.py` (full records) and `drift_matched.py` (matched years) |
| `01_raw/kalam_map/` | Kalam Landsat 5 NIRv drift-trend map (topocorr diagnose) | the example notebook `examples/kalam.ipynb` of topocorr 0.1.0 (Earth Engine) |
| `01_raw/ghandruk_map/` | Ghandruk Landsat 5 NIRv drift-trend map (topocorr diagnose) | notebook 17 (Earth Engine) |
| `03_analysis_ready/tile_preserve/`, `tile_review/`, `synthetic/` | intermediate results | written by notebooks 22-29 |
| `01_raw/hja_tv010/extracted/` | H.J. Andrews TV010 permanent plots | EDI package (Data sources) |
| `01_raw/glo30_tiles/` | Copernicus DEM GLO-30 tiles at the TV010 stands | AWS open data (Data sources) |
| `01_raw/resolve_ecoregions/` | RESOLVE Ecoregions 2017 | download (Data sources) |
| `01_raw/ee_cost_test/`, `ee_pilot/`, `mask_test/`, `paint_clip_test/`, `sample_test/`, `lean_test/` | test exports | notebooks 03, 05, 08, 10, 11 and 12 |

## Data sources

All inputs are openly available:

| Dataset | Identifier | Use | Licence |
|---|---|---|---|
| Landsat 5 TM and Landsat 7 ETM+ Collection 2 Level 2 surface reflectance | LANDSAT/LT05/C02/T1_L2, LANDSAT/LE07/C02/T1_L2 | Point time series at the nine tiles; drift-trend maps (topocorr diagnose) | USGS, public domain |
| Landsat 8-9 OLI Collection 2 Level 2 surface reflectance | LANDSAT/LC08/C02/T1_L2, LANDSAT/LC09/C02/T1_L2 | Drift-free reference at the tiles (illumination by year) | USGS, public domain |
| Landsat 5 scene metadata | LANDSAT/LT05/C02/T1_L2 (scene centre time, sun angles) | Overpass time per WRS-2 path/row: drift strength and availability | USGS, public domain |
| WRS-2 descending path/row polygons | USGS WRS-2 | Path/row of each map pixel | USGS, public domain |
| Copernicus DEM GLO-30 | COPERNICUS/DEM/GLO30_2024_1 (tiles); AWS open data (TV010 stands) | Slope, aspect and illumination at the tiles; stand exposure (supplement) | Copernicus DEM licence (free) |
| MERIT DEM v1.0.3 | MERIT/DEM/v1_0_3 | Slope and aspect for the exposure map | CC BY-NC 4.0 / ODbL 1.0 |
| Global Forest Change v1.13 | UMD/hansen/global_forest_change_2025_v1_13 | Tree cover 2000 (forest >= 10 % and >= 30 %); loss (stable forest) | CC BY 4.0 |
| ESA WorldCover v200 | ESA/WorldCover/v200/2021 | Tree-cover strata of the tile points | CC BY 4.0 |
| GMBA Mountain Inventory v2.0 (standard) | doi:10.48601/earthenv-t9k2-1407 | Mountain mask of the exposure map | CC BY 4.0 |
| MODIS MOD13A3 v061 | MODIS/061/MOD13A3 | Forest NIRv level to convert exposure into an expected artefact | NASA LP DAAC, no restrictions |
| H.J. Andrews TV010 permanent plots | knb-lter-and.2742.28, doi:10.6073/pasta/dc4be3db15934e0e5eb4820f56e5d569 | Ground growth against exposure (supplement) | CC BY 4.0 |
| RESOLVE Ecoregions 2017 | Dinerstein et al., 2017 | Ecoregion and biome of the tiles (Table 1) | CC BY 4.0 |

## Licences

Code: MIT (`LICENSE`). Tables, figures, the scene inventory and the drift-exposure product: CC BY 4.0
(`LICENSE-DATA`).

## How to cite

Mehmood, K., Shahzad, F., 2026. Code and data for: Landsat 5 orbit drift creates opposite false trends on west- and east-facing mountain forest slopes, largest in near-infrared indices (version 1.1.0). Zenodo. https://doi.org/10.5281/zenodo.24598888

Citation metadata: `CITATION.cff`.

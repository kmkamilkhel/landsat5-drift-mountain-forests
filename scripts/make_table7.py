"""Write Table 7 of the manuscript (predicted drift artefact for the settings of published studies) from the results
register. Values: notebook 36 (published audit) and notebook 35 (Xie et al. 2025). Run from the project root."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = {r["key"]: r for r in csv.DictReader((ROOT / "logs" / "results_register.csv").open(encoding="utf-8"))}
OUT = ROOT / "analyses" / "method-paper" / "tables" / "paper" / "table7_published_studies.csv"


def v(key, nd=2):
    x = float(REG[key]["value"])
    return f"{x:+.{nd}f}"


def rng(key, nd=2):
    r = REG[key]
    return f"{float(r['ci_low']):+.{nd}f} to {float(r['ci_high']):+.{nd}f}"


a = "audit_"
xmin = min(float(REG["xie_viab_grid_A_we_min"]["value"]), float(REG["xie_viab_grid_B_we_min"]["value"]))
xmax = max(float(REG["xie_viab_grid_A_we_max"]["value"]), float(REG["xie_viab_grid_B_we_max"]["value"]))
rows = [
    ["Xie et al. (2025)", "NDVI; grassland, Tibetan Plateau; 1991-2020; Landsat 5, 7, 8",
     f"W - E: Landsat 5 alone {v('xie_viab_l5only_we')}; full record {v('xie_viab_central_A_we')} "
     f"({xmin:+.1f} to {xmax:+.1f}; median curve of six tiles); "
     f"{float(REG['xie_viab_ctile_kalam_A_curve']['value']):+.1f} to {float(REG['xie_viab_ctile_aizu_A_curve']['value']):+.1f} "
     "with the three curves fitted over the run zeniths",
     "W - E +5.0",
     f"Landsat 5 drift {abs(float(REG[a + 'xie_l5only_share_pct']['value'])):.0f} % of the difference, opposite sign; "
     "sign of the Landsat 8 step not settled"],
    ["Bayle et al. (2025)", "kNDVI; treeline larch forest, south-western Alps; 1984-2023; Landsat 5, 7, 8",
     f"W {v(a + 'bayle25_kndvi_44n_w_slope_central')} ({rng(a + 'bayle25_kndvi_44n_w_slope_central')}); "
     f"E {v(a + 'bayle25_kndvi_44n_e_slope_central')} ({rng(a + 'bayle25_kndvi_44n_e_slope_central')})",
     "+31 (forest-expansion pixels)",
     f"{float(REG[a + 'bayle25_kndvi_w_share_pct']['value']):+.1f} % (W) and "
     f"{float(REG[a + 'bayle25_kndvi_e_share_pct']['value']):+.1f} % (E) of the reported trend; sign not settled"],
    ["Baglioni et al. (2025)", "EVI; forestline forest, Italian Alps (46 N); 1984-2023; Landsat 5, 7, 8, 9",
     f"W {v(a + 'baglioni_evi_46n_w_slope_central', 1)} ({rng(a + 'baglioni_evi_46n_w_slope_central', 1)}); "
     f"E {v(a + 'baglioni_evi_46n_e_slope_central', 1)} ({rng(a + 'baglioni_evi_46n_e_slope_central', 1)})",
     "trend significance only", "sign stable (19 curves, five tiles); Apennines (42 N) nearly the same"],
    ["Fan et al. (2024)", "EVI2; subtropical forest, southern China; 1987-2021; Landsat 5, then 7 (2012), then 8",
     f"W {v(a + 'fan_evi2_25n_w_slope_central', 1)} ({rng(a + 'fan_evi2_25n_w_slope_central', 1)}); "
     f"E {v(a + 'fan_evi2_25n_e_slope_central', 1)} ({rng(a + 'fan_evi2_25n_e_slope_central', 1)})",
     "natural forest +3.28 % per decade",
     f"{float(REG[a + 'fan_evi2_w_pct_per_decade']['value']):+.2f} % (W) and "
     f"{float(REG[a + 'fan_evi2_e_pct_per_decade']['value']):+.2f} % (E) of the EVI2 level per decade; sign stable (7 curves, two Himalayan tiles)"],
    ["Zou et al. (2025)", "NDVI (annual maximum); alpine vegetation, 30, 46 and 62 N; 1984-2023; all Landsat sensors",
     f"polar - equatorial {v(a + 'zou_ndvi_30n_polar_minus_equatorial_central', 1)} to "
     f"{v(a + 'zou_ndvi_62n_polar_minus_equatorial_central', 1)}; every range crosses zero",
     "share of cells only", "small; sign not settled"],
    ["Chipman et al. (2026)", "NDVI (summer mean); alpine heath, 44 N; 1984-2024; Landsat 5, 7, 8, 9",
     f"NE - NW {v(a + 'chipman_ndvi_44n_ne_minus_nw_central')} ({rng(a + 'chipman_ndvi_44n_ne_minus_nw_central')})",
     "frequency of greening cells only", "small; sign not settled"],
]
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["Study", "Index; cover and region; years; sensors", "Predicted artefact, central (range)",
                "Reported effect", "Reading"])
    w.writerows(rows)
for r in rows:
    print(" | ".join(r))

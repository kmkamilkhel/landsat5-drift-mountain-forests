"""Sun position and the geometry-only drift exposure (no reflectance)."""

from __future__ import annotations

import datetime as dt

import numpy as np

REFERENCE_DOY = {"north": 196, "south": 15}  # 15 July, 15 January


def sun_position(lat, lon, utc: np.ndarray):
    """Solar zenith and azimuth (degrees, azimuth clockwise from true north) for UTC datetimes (NOAA formulas)."""
    utc = np.asarray(utc, dtype="datetime64[ms]")
    jd = (utc - np.datetime64("2000-01-01T12:00:00", "ms")) / np.timedelta64(1, "D") + 2451545.0
    t = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + t * (36000.76983 + t * 0.0003032), 360)
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    mr = np.radians(m)
    c = (np.sin(mr) * (1.914602 - t * (0.004817 + 0.000014 * t)) + np.sin(2 * mr) * (0.019993 - 0.000101 * t)
         + np.sin(3 * mr) * 0.000289)  # fmt: skip
    true_long = l0 + c
    omega = 125.04 - 1934.136 * t
    app_long = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    eps0 = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60
    eps = eps0 + 0.00256 * np.cos(np.radians(omega))
    decl = np.degrees(np.arcsin(np.sin(np.radians(eps)) * np.sin(np.radians(app_long))))
    y = np.tan(np.radians(eps / 2)) ** 2
    l0r = np.radians(l0)
    eq_time = 4 * np.degrees(
        y * np.sin(2 * l0r) - 2 * e * np.sin(mr) + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
        - 0.5 * y * y * np.sin(4 * l0r) - 1.25 * e * e * np.sin(2 * mr)
    )  # fmt: skip
    minutes = (utc - utc.astype("datetime64[D]")) / np.timedelta64(1, "m")
    true_solar = np.mod(minutes + eq_time + 4 * lon, 1440)
    hour_angle = true_solar / 4 - 180
    la, de, ha = np.radians(lat), np.radians(decl), np.radians(hour_angle)
    cos_z = np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de) * np.cos(ha)
    zen = np.degrees(np.arccos(np.clip(cos_z, -1, 1)))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(de) * np.cos(la))) + 180
    return zen, np.mod(az, 360)


def solar_constants(doy: int, year: int = 2000) -> tuple[float, float]:
    """Declination (degrees) and equation of time (minutes) at noon UTC of a day of year (NOAA formulas)."""
    t_utc = np.array([utc_at(year, doy, 0.0, 12.0)])
    jd = (t_utc - np.datetime64("2000-01-01T12:00:00", "ms")) / np.timedelta64(1, "D") + 2451545.0
    t = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + t * (36000.76983 + t * 0.0003032), 360)
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    mr = np.radians(m)
    c = (np.sin(mr) * (1.914602 - t * (0.004817 + 0.000014 * t)) + np.sin(2 * mr) * (0.019993 - 0.000101 * t)
         + np.sin(3 * mr) * 0.000289)  # fmt: skip
    omega = 125.04 - 1934.136 * t
    app_long = l0 + c - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    eps0 = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60
    eps = eps0 + 0.00256 * np.cos(np.radians(omega))
    decl = np.degrees(np.arcsin(np.sin(np.radians(eps)) * np.sin(np.radians(app_long))))
    y = np.tan(np.radians(eps / 2)) ** 2
    l0r = np.radians(l0)
    eq_time = 4 * np.degrees(
        y * np.sin(2 * l0r) - 2 * e * np.sin(mr) + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
        - 0.5 * y * y * np.sin(4 * l0r) - 1.25 * e * e * np.sin(2 * mr)
    )  # fmt: skip
    return float(decl[0]), float(eq_time[0])


def local_solar_hours(lon, utc: np.ndarray) -> np.ndarray:
    """Local mean solar time (hours) of UTC datetimes at longitude ``lon``."""
    utc = np.asarray(utc, dtype="datetime64[ms]")
    minutes = (utc - utc.astype("datetime64[D]")) / np.timedelta64(1, "m")
    return np.mod(minutes / 60 + lon / 15, 24)


def utc_at(year: int, doy: int, lon: float, local_hours: float) -> np.datetime64:
    """UTC datetime of a local mean solar time on a day of year."""
    day = dt.datetime(year, 1, 1) + dt.timedelta(days=doy - 1)
    utc = day + dt.timedelta(hours=local_hours - lon / 15)
    return np.datetime64(utc, "ms")


def cos_incidence(zen, azi, slope, aspect):
    """cos i for sun (zenith, azimuth) and terrain (slope, aspect), all in degrees; broadcasts."""
    z, a, s, asp = (np.radians(np.asarray(v, dtype=float)) for v in (zen, azi, slope, aspect))
    return np.cos(z) * np.cos(s) + np.sin(z) * np.sin(s) * np.cos(a - asp)


def reference_doy(lat: float) -> int:
    return REFERENCE_DOY["north" if lat >= 0 else "south"]


def drift_strength(lat, lon, early_hours, late_hours, slope, aspect, year=2000, doy=None):
    """P1: cos i at the late minus the early overpass time, on the reference date, per point."""
    doy = reference_doy(lat) if doy is None else doy
    out = []
    for hours in (early_hours, late_hours):
        z, a = sun_position(lat, lon, np.array([utc_at(year, doy, lon, hours)]))
        out.append(cos_incidence(z[0], a[0], slope, aspect))
    return out[1] - out[0]


def season_removed_slope(years, values, harmonics=2):
    """OLS coefficient of year in values ~ 1 + year + harmonics of the day of year (per year)."""
    years = np.asarray(years, dtype=float)
    frac = 2 * np.pi * (years % 1)
    cols = [np.ones_like(years), years - years.mean()]
    for k in range(1, harmonics + 1):
        cols += [np.cos(k * frac), np.sin(k * frac)]
    x = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(x, values, rcond=None)
    return coef[1]

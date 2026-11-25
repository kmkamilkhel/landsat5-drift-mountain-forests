"""Path/row table: overpass times that cross 00:00 UTC (near 140-150 E) must give a normal availability."""

import numpy as np
import pandas as pd
import pytest

from drift import pathrows

DRIFT_MIN_PER_YR = 2.0  # synthetic orbit drift of the local overpass time


def scenes(path: int, row: int, lon: float, start_local_h: float = 9.75) -> list[dict]:
    """Twelve clear scenes a year, 1990-2011, local overpass time drifting later by DRIFT_MIN_PER_YR."""
    out = []
    for year in range(1990, 2012):
        for month in range(1, 13):
            local = start_local_h + DRIFT_MIN_PER_YR / 60 * (year + (month - 0.5) / 12 - 1990)
            utc = local - lon / 15
            day = pd.Timestamp(year=year, month=month, day=15) + pd.Timedelta(days=np.floor(utc / 24))
            secs = round((utc % 24) * 3600)
            out.append({"WRS_PATH": path, "WRS_ROW": row, "DATE_ACQUIRED": day.strftime("%Y-%m-%d"),
                        "SCENE_CENTER_TIME": f"{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}.0000000Z",
                        "CLOUD_COVER": 10.0, "CLOUD_COVER_LAND": 10.0, "SUN_AZIMUTH": 140.0, "SUN_ELEVATION": 50.0})
    return out


@pytest.fixture
def meta() -> pd.DataFrame:
    rows = scenes(150, 35, 10.0) + scenes(140, 40, 30.0) + scenes(130, 40, 60.0)  # overpass 3-9 h UTC
    rows += scenes(96, 80, 150.0)  # overpass from 23.75 h (previous day) to 0.45 h UTC: crosses midnight
    return pd.DataFrame(rows)


def test_midnight_crossing_gives_normal_availability(meta):
    t = pathrows.table(meta).set_index(["path", "row"])
    normal = t.loc[(150, 35), "availability"]
    crossing = t.loc[(96, 80)]
    assert normal == pytest.approx(1.0, abs=0.05)
    assert crossing["availability"] == pytest.approx(normal, abs=0.02)
    shift_h = crossing["late_utc_h"] - crossing["early_utc_h"]  # 1995-1996 to 2006-2007: about 11 years of drift
    assert shift_h == pytest.approx(11 * DRIFT_MIN_PER_YR / 60, abs=0.05)
    assert crossing["assessable"] == 1


def test_without_unwrap_the_crossing_path_row_breaks(meta, monkeypatch):
    # guards the test above: the same data without the unwrap step gives the old failure
    monkeypatch.setattr(pathrows, "unwrap_utc", lambda m: m)
    t = pathrows.table(meta).set_index(["path", "row"])
    assert t.loc[(96, 80), "availability"] < 0

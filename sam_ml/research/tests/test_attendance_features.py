"""Tests de durées, clés et agrégats sur exemples artificiels indépendants."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attendance_features import wide_to_long, match_and_compute, aggregate_attendance, FEATURES


def compute(arrival, departure, employee="1", date="2015-01-02"):
    first = pd.DataFrame({"employee_id": [employee], date: [arrival]}, dtype="string")
    last = pd.DataFrame({"employee_id": [employee], date: [departure]}, dtype="string")
    return match_and_compute(wide_to_long(first, "arrival"), wide_to_long(last, "departure"))


def test_normal_day_decimal_hours():
    daily = compute("2015-01-02 09:15:00", "2015-01-02 17:45:00")
    assert daily.valid_day.iloc[0]
    assert daily.daily_hours.iloc[0] == 8.5
    assert not daily.long_day.iloc[0]


@pytest.mark.parametrize("arrival,departure,incomplete", [("NA", "2015-01-02 17:00:00", True),
                                                          ("2015-01-02 09:00:00", "NA", True),
                                                          ("NA", "NA", False)])
def test_missing_event_does_not_become_zero(arrival, departure, incomplete):
    daily = compute(arrival, departure)
    assert daily.incomplete.iloc[0] == incomplete
    assert pd.isna(daily.daily_hours.iloc[0])
    feature = aggregate_attendance(daily).iloc[0]
    assert feature.ValidDaysCount == feature.LongDaysCount == 0
    assert pd.isna(feature.LongDaysRatio) and pd.isna(feature.AverageDailyHours)
    assert pd.isna(feature.StdDailyHours)


@pytest.mark.parametrize("arrival,departure,flag", [
    ("2015-01-02 18:00:00", "2015-01-02 09:00:00", "negative_duration"),
    ("2015-01-02 09:00:00", "2015-01-04 10:00:00", "over_24_hours"),
    ("2015-01-02 09:00:00", "2015-01-02 09:00:00", "zero_duration"),
    ("not-a-time", "2015-01-02 17:00:00", "invalid_timestamp"),
    ("2015-01-03 09:00:00", "2015-01-03 17:00:00", "date_mismatch"),
])
def test_invalid_duration_or_time_excluded(arrival, departure, flag):
    daily = compute(arrival, departure)
    assert daily[flag].iloc[0]
    assert not daily.valid_day.iloc[0] and pd.isna(daily.daily_hours.iloc[0])


def test_night_shift_not_repaired_with_automatic_24_hours():
    daily = compute("2015-01-02 22:00:00", "2015-01-03 06:00:00")
    assert daily.possible_night_shift.iloc[0]
    assert daily.raw_duration_hours.iloc[0] == 8
    assert pd.isna(daily.daily_hours.iloc[0])  # Convention de shift non confirmée.
    negative = compute("2015-01-02 22:00:00", "2015-01-02 06:00:00")
    assert negative.raw_duration_hours.iloc[0] == -16


def test_aggregation_hand_calculated_and_strict_threshold():
    a = pd.DataFrame({"employee_id": ["1"], "2015-01-02": ["2015-01-02 09:00:00"], "2015-01-05": ["2015-01-05 09:00:00"]})
    b = pd.DataFrame({"employee_id": ["1"], "2015-01-02": ["2015-01-02 17:00:00"], "2015-01-05": ["2015-01-05 19:00:00"]})
    daily = match_and_compute(wide_to_long(a, "arrival"), wide_to_long(b, "departure"))
    feature = aggregate_attendance(daily).iloc[0]
    assert feature.AverageDailyHours == feature.MedianDailyHours == 9
    assert feature.StdDailyHours == pytest.approx(np.sqrt(2))
    assert feature.MinDailyHours == 8 and feature.MaxDailyHours == 10
    assert feature.ValidDaysCount == 2 and feature.LongDaysCount == 1 and feature.LongDaysRatio == .5
    assert feature.AverageArrivalTime == 9 and feature.AverageDepartureTime == 18
    exactly9 = compute("2015-01-02 09:00:00", "2015-01-02 18:00:00")
    assert not exactly9.long_day.iloc[0]
    assert pd.isna(aggregate_attendance(exactly9).StdDailyHours.iloc[0])


def test_outer_join_dates_align_and_preserve_unmatched_keys():
    a = wide_to_long(pd.DataFrame({"employee_id": ["1"], "2015-01-02": ["2015-01-02 09:00:00"]}), "arrival")
    b = wide_to_long(pd.DataFrame({"employee_id": ["1"], "2015-01-05": ["2015-01-05 17:00:00"]}), "departure")
    daily = match_and_compute(a,b)
    assert len(daily) == 2 and daily.incomplete.sum() == 2
    assert daily.valid_day.sum() == 0
    with pytest.raises(ValueError, match="dupliquée"):
        match_and_compute(pd.concat([a,a]), b)


def test_melt_keeps_entire_grid_and_rejects_repeated_employee():
    wide = pd.DataFrame({"employee_id": ["1", "2"], "2015-01-02": ["NA", "NA"], "2015-01-05": ["NA", "NA"]})
    long = wide_to_long(wide, "arrival")
    assert len(long) == 4 and not long.duplicated(["employee_id", "date"]).any()
    assert long.arrival.isna().all()
    daily = match_and_compute(long, wide_to_long(wide, "departure"))
    features = aggregate_attendance(daily)
    assert len(features) == features.employee_id.nunique() == 2
    with pytest.raises(ValueError):
        wide_to_long(pd.concat([wide,wide.iloc[:1]]), "arrival")


def test_export_identifiers_quality_and_no_target():
    manifest_path = ROOT / "docs/attendance_features_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Exécuter le feature engineering avant le contrôle des sorties")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    table = pd.read_csv(ROOT / "data/intermediate/employee_attendance_features.csv", dtype={"employee_id":"string"})
    ids = pd.read_csv(ROOT / "data/intermediate/in_time.csv", usecols=["employee_id"], dtype="string")
    assert table.employee_id.is_unique and set(table.employee_id) == set(ids.employee_id)
    assert list(table) == ["employee_id", *FEATURES]
    assert "Attrition" not in table and manifest["attrition_accessed"] is False
    assert table.ValidDaysCount.sum() == manifest["valid_day_count"]
    assert (table.LongDaysCount <= table.ValidDaysCount).all()
    valid = table.ValidDaysCount.gt(0)
    assert np.allclose(table.loc[valid,"LongDaysRatio"], table.loc[valid,"LongDaysCount"]/table.loc[valid,"ValidDaysCount"])
    assert np.allclose(table.AverageDailyHours, table.AverageDepartureTime-table.AverageArrivalTime)

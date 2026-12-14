"""Contrôles indépendants des traitements et des fichiers intermédiaires."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clean_data import canonical_name, clean_table, resolve_duplicates, load_intermediate


def test_names_dates_alias_and_collision():
    assert canonical_name("EmployeeID") == canonical_name("Unnamed: 0") == "employee_id"
    assert canonical_name("YearsWithCurrManager") == canonical_name("YearsWithCurrentManager") == "years_with_current_manager"
    assert canonical_name("YearsSinceLastPromotion") == "years_since_last_promotion"
    assert canonical_name("2015-01-02") == "2015-01-02"
    with pytest.raises(ValueError, match="Collision"):
        clean_table(pd.DataFrame({"EmployeeID": ["1"], "employee_id": ["1"]}, dtype="string"), "synthetic.csv")


def test_structural_types_trim_missing_extreme_and_target():
    raw = pd.DataFrame({"EmployeeID": ["1", "2", "3"], "Age": ["18", "31", "40"],
                        "Over18": ["Y", "Y", "Y"], "MonthlyIncome": ["999999999", "100", "NA"],
                        "JobSatisfaction": ["4", "NA", "1"], "Attrition": [" No ", "NA", "Yes"]}, dtype="string")
    before = raw.copy(deep=True)
    clean, events, removed, invalid = clean_table(raw, "synthetic.csv")
    assert str(clean.age.dtype) == "Int64"
    assert str(clean.monthly_income.dtype) == "Float64"
    assert clean.monthly_income.iloc[0] == 999999999
    assert clean.attrition.iloc[0] == "No" and pd.isna(clean.attrition.iloc[1])
    assert pd.isna(clean.job_satisfaction.iloc[1])
    assert clean.age.iloc[0] == 18 and clean.over_18.iloc[0] == "Y"
    assert len(clean) == 3 and removed.empty and invalid.empty
    assert sum(e["observations_concernees"] for e in events if e["operation"] == "espaces") == 1
    pd.testing.assert_frame_equal(raw, before)


def test_invalid_cell_marked_not_entire_employee_deleted():
    raw = pd.DataFrame({"EmployeeID": ["1", "2"], "MonthlyIncome": ["-20", "150"],
                        "JobSatisfaction": ["5", "2"], "Attrition": ["unknown", "No"]}, dtype="string")
    clean, _, removed, invalid = clean_table(raw, "synthetic.csv")
    assert len(clean) == 2 and removed.empty
    assert clean.loc[0, ["monthly_income", "job_satisfaction", "attrition"]].isna().all()
    assert len(invalid) == 3
    assert set(invalid.employee_id) == {"1"}
    assert clean.loc[1, "attrition"] == "No"


def test_badges_missing_invalid_date_and_no_fill():
    raw = pd.DataFrame({"Unnamed: 0": ["1", "2", "3"],
                        "2015-01-02": ["2015-01-02 09:15:00", "NA", "2015-01-03 09:15:00"]}, dtype="string")
    clean, _, _, invalid = clean_table(raw, "in_time.csv")
    assert str(clean["2015-01-02"].dtype) == "datetime64[ns]"
    assert clean["2015-01-02"].iloc[0] == pd.Timestamp("2015-01-02 09:15:00")
    assert clean["2015-01-02"].iloc[1:].isna().all()
    assert len(clean) == 3 and len(invalid) == 1


def test_remove_only_confirmed_full_row_duplicate():
    frame = pd.DataFrame({"employee_id": ["1", "1", "2"], "age": [30, 30, 30]})
    clean, removed = resolve_duplicates(frame)
    assert clean.employee_id.tolist() == ["1", "2"]
    assert removed.employee_id.tolist() == ["1"]
    assert removed.ligne_source_1_base.tolist() == [3]
    assert len(frame) == 3


def test_conflicting_identifier_blocks_instead_of_choosing():
    frame = pd.DataFrame({"employee_id": ["1", "1"], "age": [30, 31]})
    with pytest.raises(ValueError, match="contradictoires"):
        resolve_duplicates(frame)


def test_similar_profiles_different_employees_kept():
    frame = pd.DataFrame({"employee_id": ["1", "2", "3"], "age": [30, 30, 30]})
    clean, removed = resolve_duplicates(frame)
    assert len(clean) == 3 and removed.empty


def test_intermediate_roundtrip_all_columns_and_missing():
    manifest_path = ROOT / "data" / "intermediate" / "manifest_nettoyage.json"
    if not manifest_path.is_file():
        pytest.skip("Exécuter le nettoyage avant le contrôle d'intégration")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tables = load_intermediate(ROOT)
    audit = json.loads((ROOT / "results" / "metrics" / "audit" / "synthese_audit.json").read_text(encoding="utf-8"))
    for source in audit["structure"]:
        table = tables[source["fichier"]]
        assert table.shape == (source["lignes"], source["colonnes"])
        assert table.employee_id.is_unique and table.employee_id.notna().all()
        assert int(table.isna().sum().sum()) == source["cellules_manquantes"]
    assert manifest["rows_deleted"] == manifest["invalid_cells_marked_missing"] == 0
    assert manifest["statistical_imputation"] is False

"""Tests utiles des méthodes et de la couverture des sorties de l'audit."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_data import iqr_summary, near_core_profiles
from load_data import load_raw_tables


def test_iqr_flags_extreme_but_retains_input():
    sample = pd.Series([1, 2, 3, 4, 5, 6, 7, 100, None])
    before = sample.copy(deep=True)
    result = iqr_summary(sample)
    assert result["n"] == 8
    assert result["q1"] == 2.75
    assert result["q3"] == 6.25
    assert result["borne_haute"] == 11.5
    assert result["atypiques"] == 1
    pd.testing.assert_series_equal(before, sample)


def test_near_search_uses_all_blocks_and_excludes_self_pairs():
    frame = pd.DataFrame({"x": [str(i) for i in range(40)], "y": ["a"] * 39 + ["b"]})
    pairs = near_core_profiles(frame)
    actual = {(int(r.groupe_a), int(r.groupe_b)) for r in pairs.itertuples()}
    expected = {(a, b) for a in range(39) for b in range(a + 1, 39)}
    assert actual == expected
    assert all(a < b for a, b in actual)


@pytest.fixture(scope="module")
def audited():
    metrics = ROOT / "results" / "metrics" / "audit"
    if not (metrics / "synthese_audit.json").is_file():
        pytest.skip("Exécuter le notebook d'audit avant de vérifier ses sorties")
    return metrics, json.loads((metrics / "synthese_audit.json").read_text(encoding="utf-8"))


def test_dictionary_covers_every_source_column(audited):
    metrics, summary = audited
    dictionary = pd.read_csv(metrics / "dictionnaire_complet.csv")
    tables = load_raw_tables(ROOT)
    expected = {(name, column) for name, frame in tables.items() for column in frame}
    actual = set(zip(dictionary.fichier_origine, dictionary.variable))
    assert actual == expected
    assert len(dictionary) == sum(len(frame.columns) for frame in tables.values()) == summary["dictionary_rows"]
    assert dictionary[["signification", "unite", "type_statistique", "type_informatique",
                       "interet_potentiel", "risques_ethiques"]].notna().all().all()


@pytest.mark.parametrize("name", ["general_data", "manager_survey_data", "employee_survey_data", "in_time", "out_time"])
def test_full_frequencies_are_not_truncated(audited, name):
    metrics, _ = audited
    frequencies = pd.read_csv(metrics / (name + "_value_counts.csv.gz"), usecols=["variable", "effectif"])
    structure = pd.read_csv(metrics / "structure_colonnes.csv")
    selected = structure.loc[structure.fichier.eq(name + ".csv")].set_index("variable")
    totals = frequencies.groupby("variable").effectif.sum()
    assert set(totals.index) == set(selected.index)
    assert totals.eq(selected.renseignes + selected.manquants).all()
    counts = frequencies.groupby("variable").size()
    assert counts.eq(selected.uniques_renseignees + selected.manquants.gt(0).astype(int)).all()


def test_badge_pair_accounting_and_closed_dates(audited):
    metrics, summary = audited
    daily = pd.read_csv(metrics / "badgeages_par_date.csv")
    time = summary["time"]
    n = summary["profiles"]["merged_rows"]
    assert (daily.paires_valides + daily.paires_absentes + daily.entrees_sans_sortie + daily.sorties_sans_entree).eq(n).all()
    assert daily.paires_valides.sum() == time["valid_pairs"]
    assert daily.entrees_manquantes.sum() == time["missing_per_file"]
    assert daily.sorties_manquantes.sum() == time["missing_per_file"]
    assert time["missing_pairs_calendar_empty_dates"] + time["missing_pairs_other_dates"] == daily.paires_absentes.sum()
    assert daily.loc[daily.jour_entierement_vide, "date"].tolist() == time["all_empty_dates"]


def test_groups_defined_without_target_and_all_employees_accounted(audited):
    metrics, summary = audited
    assert "Attrition" not in summary["profiles"]["features_for_core"]
    assert "EmployeeID" not in summary["profiles"]["features_for_core"]
    mapping = pd.read_csv(metrics / "groupes_profils_audit.csv")
    assert mapping.EmployeeID.is_unique
    assert len(mapping) == summary["profiles"]["merged_rows"]
    assert mapping.groupe_audit.nunique() == summary["profiles"]["core_groups"]
    assert mapping.groupby("groupe_audit").size().equals(mapping.groupby("groupe_audit").taille_groupe.first())


def test_nonzero_rules_have_all_employee_details(audited):
    metrics, _ = audited
    rules = pd.read_csv(metrics / "controles_metier.csv")
    details = pd.read_csv(metrics / "observations_signalees_regles.csv")
    for row in rules.loc[rules.observations_affectees.gt(0)].itertuples():
        assert details.loc[details.regle.eq(row.regle), "EmployeeID"].nunique() == row.observations_affectees

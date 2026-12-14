"""Lecture explicite des cinq CSV bruts, sans nettoyage ni écriture."""

from pathlib import Path

import pandas as pd

CSV_FILES = (
    "general_data.csv",
    "manager_survey_data.csv",
    "employee_survey_data.csv",
    "in_time.csv",
    "out_time.csv",
)


def load_raw_tables(project_root: Path) -> dict[str, pd.DataFrame]:
    """Charger les sources en conservant identifiants et badgeages en texte.

    Les champs RH numériques sont inférés par pandas. Les valeurs ``NA`` sont
    reconnues comme manquantes, mais aucune imputation n'est effectuée.
    pandas nomme ``Unnamed: 0`` l'en-tête vide des badgeages ; ce nom de
    lecture n'est pas renommé à cette étape.
    """
    tables = {}
    for filename in CSV_FILES:
        path = project_root / "data" / "raw" / filename
        if filename in {"in_time.csv", "out_time.csv"}:
            dtype = "string"
        else:
            dtype = {"EmployeeID": "string"}
        tables[filename] = pd.read_csv(
            path, sep=",", encoding="utf-8-sig", dtype=dtype,
            keep_default_na=True, na_values=["NA"],
        )
    return tables

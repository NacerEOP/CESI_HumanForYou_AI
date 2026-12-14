"""Contrôles de collecte et de fonctionnement, sans entraînement."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collect_data import inspect_csv, inspect_zip, save_unchanged
from load_data import load_raw_tables


@pytest.fixture(scope="module")
def inventory():
    return json.loads((ROOT / "docs" / "inventaire_donnees.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", [
    "general_data.csv", "manager_survey_data.csv", "employee_survey_data.csv",
    "in_out_time.zip", "in_time.csv", "out_time.csv",
])
def test_raw_integrity(inventory, name):
    record = next(r for r in inventory["files"] if r["path"] == "data/raw/" + name)
    data = (ROOT / record["path"]).read_bytes()
    assert len(data) == record["size_bytes"]
    assert hashlib.sha256(data).hexdigest() == record["sha256"]


def test_zip_is_valid_and_extraction_is_byte_exact():
    payload = (ROOT / "data" / "raw" / "in_out_time.zip").read_bytes()
    members = inspect_zip(payload)
    assert {m["name"] for m in members} == {"in_time.csv", "out_time.csv"}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in ("in_time.csv", "out_time.csv"):
            assert archive.read(name) == (ROOT / "data" / "raw" / name).read_bytes()


def test_csv_readability_dimensions_and_identifiers(inventory):
    tables = load_raw_tables(ROOT)
    reference_ids = tables["general_data.csv"]["EmployeeID"]
    assert reference_ids.notna().all() and reference_ids.is_unique
    for name, table in tables.items():
        record = next(r for r in inventory["files"] if r["path"] == "data/raw/" + name)
        assert table.shape == (record["csv"]["rows"], record["csv"]["columns"])
        key = "Unnamed: 0" if name in {"in_time.csv", "out_time.csv"} else "EmployeeID"
        assert table[key].notna().all() and table[key].is_unique
        assert set(table[key]) == set(reference_ids)
        # Le lecteur standard garde l'en-tête vide ; pandas le nomme.
        expected_header = [name if name else f"Unnamed: {index}"
                           for index, name in enumerate(record["csv"]["header"])]
        assert list(table.columns) == expected_header


def test_existing_original_cannot_be_overwritten(tmp_path):
    target = tmp_path / "source.csv"
    save_unchanged(target, b"id,value\n1,2\n")
    with pytest.raises(ValueError, match="Refus"):
        save_unchanged(target, b"id,value\n1,3\n")
    assert target.read_bytes() == b"id,value\n1,2\n"
    assert save_unchanged(target, target.read_bytes()) == "already_present_identical"


def test_html_login_is_not_accepted_as_csv():
    with pytest.raises(ValueError, match="HTML"):
        inspect_csv(b"<!doctype html><html>Connexion CESI</html>")


def test_unexpected_zip_path_is_rejected():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("../in_time.csv", "id,time\n1,2\n")
        archive.writestr("out_time.csv", "id,time\n1,3\n")
    with pytest.raises(ValueError):
        inspect_zip(stream.getvalue())


def test_libraries_function_without_training(tmp_path):
    import ipykernel
    import joblib
    import matplotlib
    import missingno
    import notebook
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import accuracy_score

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    assert np.mean([1, 2, 3]) == 2
    assert accuracy_score([0, 1], [0, 1]) == 1
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, None, 4.0]})
    ax = sns.lineplot(data=frame, x="x", y="y")
    ax.figure.savefig(tmp_path / "seaborn.png")
    plt.close("all")
    ax = missingno.matrix(frame, sparkline=False)
    ax.figure.savefig(tmp_path / "missingno.png")
    plt.close("all")
    target = tmp_path / "roundtrip.joblib"
    joblib.dump({"status": "ok"}, target)
    assert joblib.load(target) == {"status": "ok"}
    assert (tmp_path / "seaborn.png").stat().st_size > 0
    assert (tmp_path / "missingno.png").stat().st_size > 0

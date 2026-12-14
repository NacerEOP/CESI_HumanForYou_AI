"""Exécuter le notebook de nettoyage dans un noyau neuf et tous les tests."""

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "data/raw").iterdir() if p.name != ".gitkeep"}
    started = time.monotonic()
    path = ROOT / "notebooks/02_Nettoyage_Donnees.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    def progress(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"Cellule {cell_index} : {cell.source.splitlines()[0][:80]}", flush=True)
    client = NotebookClient(notebook, timeout=600, kernel_name="humanforyou",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}}, on_cell_start=progress)
    client.execute()
    assert not any(output.output_type == "error" for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs)
    nbformat.write(notebook, path)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "--junitxml=results/metrics/tests_etape_04.xml"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(tests.stdout, flush=True)
    assert tests.returncode == 0, tests.stderr
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "data/raw").iterdir() if p.name != ".gitkeep"}
    assert before == after
    figures = sorted((ROOT / "results/figures/nettoyage").glob("*.png"))
    for figure in figures:
        with Image.open(figure) as image:
            image.verify()
    manifest = json.loads((ROOT / "data/intermediate/manifest_nettoyage.json").read_text(encoding="utf-8"))
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
              "notebook": path.relative_to(ROOT).as_posix(), "fresh_kernel": True,
              "code_cells_executed": sum(c.cell_type == "code" for c in notebook.cells),
              "pytest_exit_code": tests.returncode, "pytest_output": tests.stdout.strip(),
              "raw_sha256_before": before, "originals_unchanged": before == after,
              "typed_roundtrip_passed": manifest["typed_roundtrip_passed"],
              "statistical_imputation": False, "rows_deleted": manifest["rows_deleted"],
              "invalid_cells_marked_missing": manifest["invalid_cells_marked_missing"],
              "intermediate_files": manifest["files"], "figures_validated": [p.relative_to(ROOT).as_posix() for p in figures],
              "duration_seconds": round(time.monotonic()-started, 2)}
    (ROOT / "docs/verification_etape_04.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Rapport : docs/verification_etape_04.json", flush=True)


if __name__ == "__main__":
    main()

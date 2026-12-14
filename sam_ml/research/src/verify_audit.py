"""Exécuter l'audit dans un noyau neuf, puis tester et inventorier les sorties."""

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
    raw = ROOT / "data" / "raw"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.iterdir() if p.name != ".gitkeep"}
    started = time.monotonic()
    path = ROOT / "notebooks" / "01_Audit_Donnees.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    def progress(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"Exécution cellule {cell_index} : {cell.source.splitlines()[0][:90]}", flush=True)
    client = NotebookClient(notebook, timeout=1800, kernel_name="humanforyou",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}}, on_cell_start=progress)
    client.execute()
    errors = [output for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs if output.output_type == "error"]
    assert not errors
    nbformat.write(notebook, path)
    print("Notebook entièrement exécuté", flush=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "--junitxml=results/metrics/tests_etape_03.xml"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(tests.stdout, flush=True)
    assert tests.returncode == 0, tests.stderr
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.iterdir() if p.name != ".gitkeep"}
    assert before == after
    figures = []
    for png in sorted((ROOT / "results" / "figures" / "audit").glob("*.png")):
        if png.name == "contact_sheet.png":
            continue
        with Image.open(png) as im:
            im.verify()
        figures.append(png.relative_to(ROOT).as_posix())
    artifacts = [{"path": p.relative_to(ROOT).as_posix(), "size_bytes": p.stat().st_size,
                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                 for directory in (ROOT / "results" / "metrics" / "audit", ROOT / "results" / "figures" / "audit")
                 for p in sorted(directory.iterdir()) if p.is_file() and p.name != "contact_sheet.png"]
    outputs = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
               "notebook": path.relative_to(ROOT).as_posix(), "fresh_kernel": True,
               "code_cells_executed": sum(c.cell_type == "code" for c in notebook.cells),
               "code_cell_errors": len(errors), "pytest_exit_code": tests.returncode, "pytest_output": tests.stdout.strip(),
               "raw_sha256_before": before, "raw_files_unchanged": before == after,
               "figures_validated": figures, "artifacts": artifacts,
               "duration_seconds": round(time.monotonic() - started, 2),
               "scope": "Audit seulement ; aucun nettoyage définitif ni modèle"}
    (ROOT / "docs" / "verification_etape_03.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Rapport : docs/verification_etape_03.json", flush=True)


if __name__ == "__main__":
    main()

"""Vérifications réelles de l'étape 2, sans nettoyage ni entraînement.

Exécute pytest, le notebook et un serveur Jupyter local temporaire.
Les journaux de serveur restent temporaires et les jetons ne sont pas affichés.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("notebook", "ipykernel", "pandas", "numpy", "matplotlib", "seaborn",
            "missingno", "scikit-learn", "joblib", "pytest")


def raw_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "data" / "raw").iterdir()) if p.is_file() and p.name != ".gitkeep"}


def check_jupyter_server() -> dict:
    """Démarrer sur un port local libre, tester l'API puis arrêter le serveur."""
    with tempfile.TemporaryDirectory(prefix="humanforyou-jupyter-") as temporary:
        temp = Path(temporary)
        env = {**os.environ, "JUPYTER_RUNTIME_DIR": str(temp / "runtime")}
        with (temp / "server.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "notebook", "--no-browser", "--ip=127.0.0.1",
                 "--port=0", "--ServerApp.port_retries=0", f"--ServerApp.root_dir={ROOT}"],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                deadline = time.monotonic() + 45
                info = None
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Le serveur Jupyter s'est arrêté avant le contrôle HTTP")
                    for runtime in (temp / "runtime").glob("jpserver-*.json"):
                        try:
                            info = json.loads(runtime.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                    if info:
                        break
                    time.sleep(0.25)
                if not info:
                    raise TimeoutError("Serveur Jupyter non prêt après 45 secondes")
                base = f"http://127.0.0.1:{info['port']}"
                headers = {"Authorization": "token " + info["token"]}
                with urlopen(Request(base + "/api/status", headers=headers), timeout=10) as response:
                    status = response.status
                    json.loads(response.read())
                with urlopen(Request(base + "/api/kernelspecs", headers=headers), timeout=10) as response:
                    kernels = json.loads(response.read())["kernelspecs"]
                assert "humanforyou" in kernels
                with urlopen(Request(base + "/api/shutdown", headers=headers, method="POST", data=b""), timeout=10):
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
                return {"status": "passed", "api_status_http": status,
                        "kernel_available": "humanforyou", "server_stopped": process.poll() is not None}
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)


def main() -> None:
    started = time.monotonic()
    assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Utiliser le Python du venv du projet"
    before = raw_hashes()
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "interpreter": ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python",
        "isolated_venv": sys.prefix != sys.base_prefix,
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "imbalanced_learn_installed": any(d.metadata["Name"].lower() == "imbalanced-learn" for d in importlib.metadata.distributions()),
        "shap_installed": any(d.metadata["Name"].lower() == "shap" for d in importlib.metadata.distributions()),
    }
    dependency_check = subprocess.run([sys.executable, "-m", "pip", "check"], cwd=ROOT, capture_output=True, text=True)
    report["pip_check"] = {"exit_code": dependency_check.returncode, "output": dependency_check.stdout.strip()}
    assert dependency_check.returncode == 0, dependency_check.stdout + dependency_check.stderr
    print("Dépendances : OK", flush=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "--junitxml=results/metrics/tests_etape_02.xml"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    report["pytest"] = {"exit_code": tests.returncode, "output": tests.stdout.strip(), "stderr": tests.stderr.strip()}
    print(tests.stdout, flush=True)
    assert tests.returncode == 0, tests.stderr
    kernel = KernelSpecManager().get_kernel_spec("humanforyou")
    assert Path(kernel.argv[0]).resolve() == Path(sys.executable).resolve()
    print("Kernel HumanForYou : OK", flush=True)
    path = ROOT / "notebooks" / "01_collecte_environnement.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(notebook, timeout=120, kernel_name="humanforyou",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()
    assert not any(output.output_type == "error" for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs)
    nbformat.write(notebook, path)
    report["notebook"] = {"path": path.relative_to(ROOT).as_posix(), "status": "passed",
                          "code_cells_executed": sum(c.cell_type == "code" for c in notebook.cells),
                          "fresh_kernel": True, "working_directory": "notebooks"}
    print("Notebook exécuté depuis un noyau neuf : OK", flush=True)
    report["jupyter_server"] = check_jupyter_server()
    print("Serveur Jupyter HTTP et arrêt : OK", flush=True)
    report["raw_files_unchanged"] = before == raw_hashes()
    assert report["raw_files_unchanged"]
    report["duration_seconds"] = round(time.monotonic() - started, 2)
    report["status"] = "passed"
    (ROOT / "docs" / "verification_etape_02.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Rapport : docs/verification_etape_02.json", flush=True)


if __name__ == "__main__":
    main()

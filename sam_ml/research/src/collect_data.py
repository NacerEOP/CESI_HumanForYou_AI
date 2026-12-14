"""Collecter les sources CESI sans modifier un fichier brut déjà présent.

Exécution depuis la racine : python src/collect_data.py
Ne télécharge jamais de données depuis Kaggle.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = (
    "https://scenari.cesi.fr/scenari/cas/"
    "Diffusion_FISE_INFO_A3_Intelligence_artificielle__machine_learning__26_27_ETU/"
)
FILES = (
    "general_data.csv",
    "manager_survey_data.csv",
    "employee_survey_data.csv",
    "in_out_time.zip",
)
MANIFEST = ROOT / "docs" / "inventaire_donnees.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_csv(data: bytes) -> dict:
    """Lire toutes les lignes, sans conversion ou modification des valeurs."""
    # ASCII est un sous-ensemble d'UTF-8 : on décrit les octets observés,
    # sans prétendre retrouver l'encodage choisi par l'auteur.
    text = data.decode("utf-8-sig", errors="strict")
    if b"<html" in data[:2000].lower() or b"<!doctype html" in data[:2000].lower():
        raise ValueError("Page HTML reçue à la place d'un CSV")
    dialect = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|")
    reader = csv.reader(io.StringIO(text, newline=""), dialect)
    header = next(reader)
    if len(header) < 2:
        raise ValueError("Le CSV n'a pas plusieurs colonnes")
    rows = 0
    for line_number, row in enumerate(reader, start=2):
        if len(row) != len(header):
            raise ValueError(f"Ligne {line_number} : nombre de champs incohérent")
        rows += 1
    if not rows:
        raise ValueError("CSV sans observations")
    return {
        "encoding_observed": (
            "ASCII (compatible UTF-8)" if data.isascii() else "UTF-8-SIG" if data.startswith(b"\xef\xbb\xbf") else "UTF-8"
        ),
        "separator": dialect.delimiter,
        "rows": rows,
        "columns": len(header),
        "header": header,
        "line_endings": "CRLF" if b"\r\n" in data else "LF",
    }


def inspect_zip(data: bytes) -> list[dict]:
    """Vérifier noms, tailles, liens et CRC avant toute extraction."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        if len(members) != 2 or {m.filename for m in members} != {"in_time.csv", "out_time.csv"}:
            raise ValueError("L'archive ne contient pas exactement les deux CSV attendus")
        for member in members:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                raise ValueError("Chemin d'archive non sûr")
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Dossier ou lien inattendu dans l'archive")
            if member.flag_bits & 1:
                raise ValueError("Archive chiffrée inattendue")
            if member.file_size > 100_000_000:
                raise ValueError("Membre d'archive trop volumineux")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"CRC invalide : {bad}")
        return [
            {
                "name": m.filename,
                "size_bytes": m.file_size,
                "compressed_size_bytes": m.compress_size,
                "crc32": f"{m.CRC:08x}",
            }
            for m in members
        ]


def save_unchanged(path: Path, data: bytes) -> str:
    """Créer uniquement ; un contenu différent exige une décision explicite."""
    if path.exists():
        if sha256(path.read_bytes()) != sha256(data):
            raise ValueError(f"Refus d'écraser un original différent : {path.name}")
        return "already_present_identical"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return "created"


def fetch(url: str) -> tuple[bytes, str, str]:
    request = Request(url, headers={"User-Agent": "HumanForYou-academic-data-collection/1.0"})
    with urlopen(request, timeout=45) as response:
        data = response.read(100_000_001)
        if len(data) > 100_000_000:
            raise ValueError("Réponse trop volumineuse")
        return data, response.geturl(), response.headers.get("Content-Type", "")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    previous = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    old_records = {record["path"]: record for record in previous.get("files", [])}
    records = []
    failures = []
    checked = datetime.now(timezone.utc).isoformat()
    for name in FILES:
        url = BASE + "res/" + name
        final_url = None
        content_type = None
        try:
            data, final_url, content_type = fetch(url)
            details = {"zip_members": inspect_zip(data)} if name.endswith(".zip") else {"csv": inspect_csv(data)}
            relative = "data/raw/" + name
            disposition = save_unchanged(ROOT / relative, data)
            prior = old_records.get(relative, {})
            record = {
                "path": relative,
                "source_kind": "official_cesi_download",
                "source_url": url,
                "final_url": final_url,
                "retrieved_at_utc": prior.get("retrieved_at_utc", checked) if disposition != "created" else checked,
                "last_verified_at_utc": checked,
                "size_bytes": len(data),
                "sha256": sha256(data),
                "content_type": content_type,
                **details,
            }
            # Comparaison transparente avec les fichiers initialement fournis.
            supplied = Path.home() / "Downloads" / name
            if supplied.exists():
                record["comparison_with_user_supplied"] = {
                    "location": "Downloads/" + name,
                    "sha256": sha256(supplied.read_bytes()),
                    "identical_to_official": sha256(supplied.read_bytes()) == record["sha256"],
                }
            records.append(record)
            print(f"OK {name}: {len(data)} octets, SHA-256 {record['sha256']}", flush=True)
            if name.endswith(".zip"):
                # Extraction explicite de noms validés ; pas d'extractall().
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    extracted = [(m.filename, archive.read(m)) for m in archive.infolist()]
                # Valider tous les CSV avant d'en écrire un seul.
                inspections = {member: inspect_csv(payload) for member, payload in extracted}
                for member, payload in extracted:
                    relative_member = "data/raw/" + member
                    status = save_unchanged(ROOT / relative_member, payload)
                    old = old_records.get(relative_member, {})
                    records.append({
                        "path": relative_member,
                        "source_kind": "byte_exact_zip_extraction",
                        "source_url": url,
                        "archive_path": relative,
                        "archive_member": member,
                        "retrieved_at_utc": old.get("retrieved_at_utc", checked) if status != "created" else checked,
                        "last_verified_at_utc": checked,
                        "size_bytes": len(payload),
                        "sha256": sha256(payload),
                        "csv": inspections[member],
                    })
                    print(f"EXTRAIT {member}: {inspections[member]['rows']} lignes", flush=True)
        except (HTTPError, URLError, TimeoutError, ValueError, zipfile.BadZipFile, UnicodeError, csv.Error) as exc:
            failure = {"file": name, "url": url, "final_url": final_url,
                       "content_type": content_type, "error": str(exc)}
            failures.append(failure)
            # Un échec réseau ne doit pas effacer la traçabilité d'une
            # importation locale déjà enregistrée.
            for key in ("data/raw/" + name, "data/raw/in_time.csv", "data/raw/out_time.csv") if name.endswith(".zip") else ("data/raw/" + name,):
                if key in old_records:
                    records.append(old_records[key])
            print(f"ECHEC {name}: {exc}", flush=True)
    # Archiver le sujet indépendamment des données.
    subject = {"url": BASE + "_4_-_Projet.html"}
    try:
        data, final_url, content_type = fetch(subject["url"])
        subject.update({"final_url": final_url, "content_type": content_type})
        lower = data.lower()
        if b"humanforyou" not in lower:
            raise ValueError("Le sujet reçu ne contient pas HumanForYou ; vérifier une éventuelle page de connexion")
        target = ROOT / "docs" / "sources" / "sujet_cesi.html"
        save_unchanged(target, data)
        subject.update({"path": target.relative_to(ROOT).as_posix(), "final_url": final_url,
                        "retrieved_at_utc": previous.get("subject", {}).get("retrieved_at_utc", checked),
                        "last_verified_at_utc": checked, "size_bytes": len(data), "sha256": sha256(data),
                        "content_type": content_type, "status": "downloaded"})
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        subject.update({"status": "failed", "error": str(exc)})
    MANIFEST.write_text(json.dumps({"schema_version": 1, "last_run_at_utc": checked,
                                   "files": records, "failures": failures, "subject": subject},
                                  ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Inventaire : {MANIFEST.relative_to(ROOT)} ; echecs : {len(failures)}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

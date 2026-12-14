"""Importer les fichiers déjà fournis, en déclarant précisément leur provenance.

Cette commande n'est pas un téléchargement officiel. L'attestation CESI
correspond à la confirmation explicite donnée par l'utilisateur le 03/12/2026.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from collect_data import FILES, MANIFEST, RAW, ROOT, BASE, inspect_csv, inspect_zip, save_unchanged, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Dossier contenant les quatre originaux fournis")
    args = parser.parse_args()
    inventory = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    now = datetime.now(timezone.utc).isoformat()
    prepared = []
    for name in FILES:
        source = args.source_dir / name
        payload = source.read_bytes()
        details = {"zip_members": inspect_zip(payload)} if name.endswith(".zip") else {"csv": inspect_csv(payload)}
        prepared.append((name, payload, {
            "path": "data/raw/" + name,
            "source_kind": "user_supplied_cesi_confirmed",
            "source_location": "user_supplied_directory/" + name,
            "declared_official_url": BASE + "res/" + name,
            "provenance_confirmation": "Utilisateur, 2026-12-03 : fichiers téléchargés depuis les liens CESI officiels",
            "official_redownload_verified": False,
            "original_download_date": None,
            "local_collected_at_utc": now,
            "source_modified_at_utc": datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(),
            "size_bytes": len(payload),
            "sha256": sha256(payload),
            **details,
        }))
    # Tous les originaux et l'archive sont validés avant leur copie.
    records = []
    previous = {record["path"]: record for record in inventory.get("files", [])}
    RAW.mkdir(parents=True, exist_ok=True)
    for name, payload, record in prepared:
        disposition = save_unchanged(RAW / name, payload)
        if disposition != "created" and record["path"] in previous:
            record["local_collected_at_utc"] = previous[record["path"]].get("local_collected_at_utc", now)
        record["last_verified_at_utc"] = now
        records.append(record)
        print(f"COPIE IDENTIQUE {name} : {record['sha256']}", flush=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                extracted = [(m.filename, archive.read(m)) for m in archive.infolist()]
            descriptions = {member: inspect_csv(data) for member, data in extracted}
            for member, data in extracted:
                relative = "data/raw/" + member
                status = save_unchanged(ROOT / relative, data)
                old = previous.get(relative, {})
                records.append({
                    "path": relative,
                    "source_kind": "byte_exact_zip_extraction",
                    "archive_path": record["path"],
                    "archive_member": member,
                    "local_collected_at_utc": old.get("local_collected_at_utc", now) if status != "created" else now,
                    "last_verified_at_utc": now,
                    "size_bytes": len(data),
                    "sha256": sha256(data),
                    "csv": descriptions[member],
                })
                print(f"EXTRAIT {member} : {descriptions[member]['rows']} lignes", flush=True)
    inventory.update({"schema_version": 1, "local_import_at_utc": now, "files": records})
    MANIFEST.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

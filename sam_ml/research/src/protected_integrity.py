"""Empreintes binaires seulement : aucune interprétation des données réservées."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'results/metrics/corrections_local/protected_before.json'

def protected_snapshot(root=ROOT):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('data/raw','data/intermediate','data/processed')
            for p in (root/folder).rglob('*') if p.is_file() and p.name!='.gitkeep'}

def begin():
    SNAPSHOT.parent.mkdir(parents=True,exist_ok=True)
    if not SNAPSHOT.exists():SNAPSHOT.write_text(json.dumps(protected_snapshot(),indent=2),encoding='utf-8')

def verify():
    before=json.loads(SNAPSHOT.read_text(encoding='utf-8'))
    after=protected_snapshot()
    changed=[p for p,h in before.items() if after.get(p)!=h]
    if changed:raise ValueError('Fichiers protégés modifiés : '+', '.join(changed))
    # Les nouveaux folds ne sont pas des modifications du split préexistant.
    return {'existing_files_checked':len(before),'all_existing_files_unchanged':True,
            'new_files':[p for p in after if p not in before],'method':'SHA-256 only; no holdout parsing'}

if __name__=='__main__':begin();print('Protected baseline recorded')

"""Build a small deterministic standalone model kit from an explicit allowlist."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'artifacts/A.joblib', 'artifacts/C.joblib',
    'artifacts/professional_reference_manifest.json', 'artifacts/candidate_manifest.json',
    'models.json', 'development_protocol.py', 'requirements.txt', 'utiliser_modele.py',
    'runtime/__init__.py', 'runtime/predictor.py', 'runtime/server.py',
    'examples/request_A.json', 'examples/request_C.json',
    'examples/client.py', 'chatbot/__init__.py', 'chatbot/bridge.py',
    'chatbot/tools.json', 'chatbot/SYSTEM_PROMPT.txt', 'docs/INTEGRATION_CHATBOT.md',
    'integration/__init__.py', 'integration/config.py', 'integration/services.py',
    'integration/backend.py', 'integration/.env.example', 'integration/demarrer.ps1',
    'integration/verifier_services.py', 'integration/feature_schema.json', 'integration/openapi.json',
    'frontend/api.ts', 'frontend/demo.html', 'docs/DEMARRAGE_NACER.md',
    'docs/FRONTEND_REACT_NACER.md', 'docs/VERIFICATIONS_OLLAMA.md',
    'docs/ARCHITECTURE_NACER.md',
    'examples/chat_general.json', 'examples/chat_simulation_A.json', 'examples/chat_simulation_C.json',
    'examples/profile_A.json', 'examples/profile_C.json',
]


def main():
    spec = json.loads((ROOT/'models.json').read_text(encoding='utf-8'))
    for model in spec['models'].values():
        for key, expected in [('artifact','sha256'), ('manifest','source_manifest_sha256')]:
            if hashlib.sha256((ROOT/model[key]).read_bytes()).hexdigest() != model[expected]:
                raise ValueError('Untrusted model or manifest')
    entries = {name:(ROOT/name).read_bytes() for name in FILES}
    readme = (ROOT/'docs/README_KIT_MODELES.md').read_text(encoding='utf-8')
    entries['README.md'] = readme.replace('](DEMARRAGE_NACER.md)', '](docs/DEMARRAGE_NACER.md)').encode('utf-8')
    manifest = {'files':[dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                         for name,data in sorted(entries.items())]}
    entries['KIT_MANIFEST_SHA256.json'] = (json.dumps(manifest, indent=2)+'\n').encode('utf-8')
    target = ROOT.parent/'POUR_NACER_COMPLET.zip'
    with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in sorted(entries.items()):
            info = ZipInfo('POUR_NACER_COMPLET/'+name, date_time=(2026,12,16,0,0,0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(digest+'  '+target.name+'\n',encoding='ascii',newline='\n')
    print(f'{len(entries)} files, {target.stat().st_size} bytes; SHA-256 {digest}')


if __name__ == '__main__':
    main()

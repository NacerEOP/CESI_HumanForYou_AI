"""Copy trusted private weights without loading, training or modifying them."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_SHA256 = '1817f75e33a4d2e363abe41ccf71d1e527ada03a027de8102b257858911a1a1d'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    args = parser.parse_args()
    config = ROOT / 'models.json'
    if digest(config) != CONTRACT_SHA256:
        raise SystemExit('Untrusted model contract')
    spec = json.loads(config.read_text(encoding='utf-8'))
    sources = []
    for name, model in spec['models'].items():
        artifact = args.source_root / model['source_artifact']
        manifest = args.source_root / model['source_manifest']
        if digest(artifact) != model['sha256'] or digest(manifest) != model['source_manifest_sha256']:
            raise SystemExit('Hash mismatch: ' + name)
        sources.append((artifact, ROOT / model['artifact'], model['sha256']))
    for source, destination, expected in sources:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != expected:
            raise SystemExit('Copy integrity failure')
    print('A and C copied and verified locally. No data or training accessed.')


if __name__ == '__main__':
    main()

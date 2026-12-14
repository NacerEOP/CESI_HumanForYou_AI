"""Verify the delivered files without importing ML packages or loading a pickle."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / 'DISTRIBUTION_MANIFEST.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing or invalid distribution path: ' + item['path'])
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item['sha256']:
            raise ValueError('Modified distribution file: ' + item['path'])
    spec = json.loads((root / 'models.json').read_text(encoding='utf-8'))
    for name, model in spec['models'].items():
        for key, expected in [('artifact', 'sha256'), ('manifest', 'source_manifest_sha256')]:
            path = root / model[key]
            if hashlib.sha256(path.read_bytes()).hexdigest() != model[expected]:
                raise ValueError('Untrusted model/manifest: ' + name)
    return len(manifest['files'])


if __name__ == '__main__':
    print(f'{verify()} distribution files verified; no models loaded, no data read.')

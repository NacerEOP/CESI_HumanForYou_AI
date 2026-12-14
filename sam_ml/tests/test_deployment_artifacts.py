import json

import joblib
import pytest

from runtime.predictor import ROOT, IntegrityError, Predictor, contract, sha256


@pytest.mark.parametrize('name', ['A', 'C'])
def test_distribution_includes_exact_models_and_manifests(name):
    spec = contract()['models'][name]
    assert sha256(ROOT / spec['artifact']) == spec['sha256']
    assert sha256(ROOT / spec['manifest']) == spec['source_manifest_sha256']
    manifest = json.loads((ROOT / spec['manifest']).read_text(encoding='utf-8'))
    assert manifest['threshold'] == spec['threshold']
    assert manifest['config']['features'] == spec['features']
    assert manifest['test_evaluated'] is False


def test_tampered_manifest_refused_before_joblib_load(tmp_path, monkeypatch):
    spec = contract()['models']['A']
    (tmp_path / 'models.json').write_bytes((ROOT / 'models.json').read_bytes())
    (tmp_path / 'artifacts').mkdir()
    (tmp_path / spec['artifact']).write_bytes((ROOT / spec['artifact']).read_bytes())
    (tmp_path / spec['manifest']).write_text('{}', encoding='utf-8')
    def forbidden(*args, **kwargs):
        pytest.fail('Manifest must be checked before unpickling')
    monkeypatch.setattr(joblib, 'load', forbidden)
    with pytest.raises(IntegrityError, match='manifest hash'):
        Predictor(tmp_path)._load('A')

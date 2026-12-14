import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pytest

from runtime.predictor import (
    ROOT, InputError, IntegrityError, Predictor, check_environment, contract, prepare_request, sha256,
)
from runtime.server import make_handler


@pytest.fixture
def payload():
    return json.loads((ROOT / 'examples/request_A.json').read_text(encoding='utf-8'))


def test_exact_schema_and_order(payload):
    payload['features'] = dict(reversed(list(payload['features'].items())))
    name, frame = prepare_request(payload, contract())
    assert name == 'A'
    assert list(frame.columns) == contract()['models']['A']['features']
    assert str(frame['education'].dtype) == 'Int64'


@pytest.mark.parametrize('key,value', [
    ('employee_id', 1), ('attrition', 'Yes'), ('age', 35), ('gender', 'Male'),
])
def test_reject_extra_personal_fields(payload, key, value):
    payload['features'][key] = value
    with pytest.raises(InputError):
        prepare_request(payload, contract())


@pytest.mark.parametrize('key,value', [
    ('education', 0), ('education', 2.5), ('monthly_income', -1),
    ('monthly_income', float('nan')), ('monthly_income', float('inf')),
    ('job_level', True), ('department', ''), ('years_at_company', 2**80),
])
def test_invalid_values(payload, key, value):
    payload['features'][key] = value
    with pytest.raises(InputError):
        prepare_request(payload, contract())


def test_null_and_unknown_category(payload):
    payload['features']['monthly_income'] = None
    payload['features']['job_role'] = 'A genuinely new role'
    _, frame = prepare_request(payload, contract())
    assert frame['monthly_income'].isna().all()


def test_attendance_must_be_observed(payload):
    payload['model'] = 'C'
    payload['features']['AverageDailyHours'] = None
    with pytest.raises(InputError):
        prepare_request(payload, contract())


@pytest.mark.parametrize('change', ['missing_feature', 'unknown_model', 'extra_top_level'])
def test_invalid_request_structure(payload, change):
    if change == 'missing_feature':
        payload['features'].pop('department')
    elif change == 'unknown_model':
        payload['model'] = 'D'
    else:
        payload['employee_id'] = 1
    with pytest.raises(InputError):
        prepare_request(payload, contract())


def test_wrong_environment_refused(monkeypatch):
    monkeypatch.setattr('runtime.predictor.platform.python_version', lambda: '0.0.0')
    with pytest.raises(IntegrityError, match='Python'):
        check_environment(contract())


def test_modified_contract_refused(tmp_path):
    (tmp_path / 'models.json').write_text('{}', encoding='utf-8')
    with pytest.raises(IntegrityError):
        contract(tmp_path)


def test_corrupt_weights_refused_before_deserialization(tmp_path, monkeypatch):
    (tmp_path / 'models.json').write_bytes((ROOT / 'models.json').read_bytes())
    (tmp_path / 'artifacts').mkdir()
    (tmp_path / 'artifacts/A.joblib').write_bytes(b'not a trusted pickle')
    def forbidden(*args, **kwargs):
        pytest.fail('Unverified pickle must never be loaded')
    monkeypatch.setattr(joblib, 'load', forbidden)
    with pytest.raises(IntegrityError):
        Predictor(tmp_path)._load('A')


class FakeModel:
    classes_ = np.array([1, 0])  # Positive class is deliberately NOT column 1.

    def predict_proba(self, frame):
        threshold = 0.23557583879360103
        return np.array([[threshold, 1 - threshold]])


class MutatingModel(FakeModel):
    def predict_proba(self, frame):
        self.changed = True
        return super().predict_proba(frame)


def test_positive_class_column_and_inclusive_exact_threshold(payload, monkeypatch):
    predictor = Predictor()
    monkeypatch.setattr(predictor, '_load', lambda name: FakeModel())
    monkeypatch.setattr('runtime.predictor.sha256',
                        lambda path: predictor.spec['models']['A'][
                            'source_manifest_sha256' if str(path).endswith('.json') else 'sha256'])
    monkeypatch.setattr('runtime.predictor.contract', lambda root: predictor.spec)
    result = predictor.predict(payload)
    assert result['probability_attrition'] == result['threshold']
    assert result['prediction'] == 1


def test_model_mutation_detected(payload, monkeypatch):
    predictor = Predictor()
    model = MutatingModel()
    monkeypatch.setattr(predictor, '_load', lambda name: model)
    with pytest.raises(IntegrityError, match='mutated'):
        predictor.predict(payload)


def test_http_contract_and_errors(payload, tmp_path):
    (tmp_path / 'models.json').write_bytes((ROOT / 'models.json').read_bytes())
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(Predictor(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(base + '/health') as response:
            assert json.load(response)['models_ready'] == {'A': False, 'C': False}
        with urllib.request.urlopen(base + '/schema') as response:
            assert len(json.load(response)['C']['features']) == 22
        for body, content_type, expected in [
            (json.dumps(payload).encode(), 'application/json', 503),
            (b'{invalid', 'application/json', 422),
            (b'{}', 'application/json', 422),
            (b'{}', 'text/plain', 415),
            (b'x' * 65537, 'application/json', 413),
        ]:
            request = urllib.request.Request(base + '/predict', data=body,
                                             headers={'Content-Type': content_type})
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(request)
            assert exc.value.code == expected
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize('name', ['A', 'C'])
def test_local_trusted_model_fictitious_request_only(name, monkeypatch):
    """Optional integration: only the supplied fictional example, never any dataset."""
    spec = contract()['models'][name]
    path = ROOT / spec['artifact']
    if not path.exists():
        pytest.skip('Private trusted model not provisioned')
    before = sha256(path)
    predictor = Predictor()
    model = predictor._load(name)
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    def forbidden(*args, **kwargs):
        pytest.fail('Training forbidden during integration')
    monkeypatch.setattr(Pipeline, 'fit', forbidden)
    monkeypatch.setattr(Pipeline, 'fit_transform', forbidden)
    monkeypatch.setattr(GradientBoostingClassifier, 'fit', forbidden)
    payload = json.loads((ROOT / f'examples/request_{name}.json').read_text(encoding='utf-8'))
    payload['features']['job_role'] = 'Unknown fictitious role'
    payload['features']['environment_satisfaction'] = None
    state = joblib.hash(model)
    result = predictor.predict(payload)
    assert 0 <= result['probability_attrition'] <= 1
    assert result['threshold'] == spec['threshold']
    assert result['model_sha256'] == spec['sha256']
    assert set(result).isdisjoint({'features', 'employee_id', 'name'})
    assert joblib.hash(model) == state
    assert sha256(path) == before


def test_http_real_prediction_without_request_logging(payload, capsys):
    if not (ROOT / 'artifacts/A.joblib').exists():
        pytest.skip('Private trusted model not provisioned')
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(Predictor()))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = urllib.request.Request(
            f'http://127.0.0.1:{server.server_port}/predict',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
            assert response.headers['Cache-Control'] == 'no-store'
        assert result['model'] == 'A'
        assert 0 <= result['probability_attrition'] <= 1
        assert result['prediction'] == int(result['probability_attrition'] >= result['threshold'])
        from chatbot.bridge import dispatch_tool_call
        from examples.client import predict as http_predict
        tool_result = dispatch_tool_call(
            'predict_attrition_a', payload['features'],
            caller=lambda **kwargs: http_predict(
                **kwargs, base_url=f'http://127.0.0.1:{server.server_port}'),
        )
        assert tool_result == result
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert capsys.readouterr() == ('', '')

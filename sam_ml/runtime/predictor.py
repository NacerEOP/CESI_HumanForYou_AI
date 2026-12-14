"""Inference only. No training or access to research datasets."""
import hashlib
import importlib.metadata
import json
import math
import platform
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from development_protocol import ORDINAL_DOMAINS

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_SHA256 = '3b4529fb2d0f5fb85f8d39f2b9e13d8779fd917130a0681432e03ef4da0fb2d3'


class InputError(ValueError):
    pass


class IntegrityError(RuntimeError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract(root=ROOT):
    path = Path(root) / 'models.json'
    if sha256(path) != CONTRACT_SHA256:
        raise IntegrityError('Model contract hash mismatch')
    return json.loads(path.read_text(encoding='utf-8'))


def check_environment(spec):
    if platform.python_version() != spec['python']:
        raise IntegrityError('Python version differs from reference environment')
    for package, version in spec['packages'].items():
        if importlib.metadata.version(package) != version:
            raise IntegrityError('Package version mismatch: ' + package)


def prepare_request(payload, spec):
    if not isinstance(payload, dict) or set(payload) != {'model', 'features'}:
        raise InputError('Expected only model and features')
    name = payload['model']
    if not isinstance(name, str) or name not in spec['models']:
        raise InputError('Model must be A or C')
    model_spec = spec['models'][name]
    values = payload['features']
    if not isinstance(values, dict) or set(values) != set(model_spec['features']):
        raise InputError('Features must match GET /schema exactly; no identifiers or target')
    cleaned = {}
    for key in model_spec['features']:
        value = values[key]
        dtype = model_spec['dtypes'][key]
        if value is None:
            if key == 'AverageDailyHours':
                raise InputError('C needs observed AverageDailyHours; use A when unavailable')
            cleaned[key] = None
            continue
        if dtype == 'string':
            if not isinstance(value, str) or not value.strip() or len(value) > 200:
                raise InputError('Invalid text category: ' + key)
            cleaned[key] = value.strip()
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputError('Expected finite number: ' + key)
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or value < 0:
            raise InputError('Invalid numeric value: ' + key)
        if dtype == 'Int64' and (value != int(value) or value > np.iinfo(np.int64).max):
            raise InputError('Expected nonnegative integer: ' + key)
        if key in ORDINAL_DOMAINS and value not in ORDINAL_DOMAINS[key]:
            raise InputError('Ordinal level outside allowed range: ' + key)
        if key == 'monthly_income' and value <= 0:
            raise InputError('Monthly income must be positive')
        if key == 'AverageDailyHours' and not 0 < value <= 24:
            raise InputError('AverageDailyHours must be observed decimal hours in (0,24]')
        cleaned[key] = value
    frame = pd.DataFrame([cleaned], columns=model_spec['features']).astype(model_spec['dtypes'])
    return name, frame


class Predictor:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.spec = contract(self.root)
        check_environment(self.spec)
        self._models = {}
        self._lock = threading.Lock()

    def _load(self, name):
        spec = self.spec['models'][name]
        path = (self.root / spec['artifact']).resolve()
        if not path.is_relative_to(self.root) or sha256(path) != spec['sha256']:
            raise IntegrityError('Untrusted model hash')
        manifest_path = self.root / spec['manifest']
        if sha256(manifest_path) != spec['source_manifest_sha256']:
            raise IntegrityError('Untrusted source manifest hash')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (manifest['model_sha256'] != spec['sha256']
                or manifest['threshold'] != spec['threshold']
                or manifest['config']['features'] != spec['features']):
            raise IntegrityError('Source manifest disagrees with inference contract')
        if name not in self._models:
            # Joblib is executable serialization: only the verified trusted files are allowed.
            model = joblib.load(path)
            if list(model.feature_names_in_) != spec['features']:
                raise IntegrityError('Learned feature order mismatch')
            if set(model.classes_) != {0, 1}:
                raise IntegrityError('Unexpected learned classes')
            estimator = model.steps[-1][1]
            if estimator.__class__.__name__ != spec['algorithm']:
                raise IntegrityError('Estimator mismatch')
            if any(estimator.get_params()[key] != value for key, value in spec['parameters'].items()):
                raise IntegrityError('Learned estimator parameters mismatch')
            self._models[name] = model
        return self._models[name]

    def predict(self, payload):
        name, frame = prepare_request(payload, self.spec)
        spec = self.spec['models'][name]
        with self._lock:
            contract(self.root)
            model = self._load(name)
            before = joblib.hash(model)
            probabilities = np.asarray(model.predict_proba(frame))
            if joblib.hash(model) != before:
                raise IntegrityError('Prediction mutated the model')
            if (probabilities.shape != (1, 2) or not np.isfinite(probabilities).all()
                    or (probabilities < 0).any() or (probabilities > 1).any()
                    or not np.allclose(probabilities.sum(axis=1), 1)):
                raise IntegrityError('Invalid probabilities')
            column = list(model.classes_).index(1)
            probability = float(probabilities[0, column])
            # Recheck disk integrity after inference as well.
            if sha256(self.root / spec['artifact']) != spec['sha256']:
                raise IntegrityError('Model file changed during prediction')
            if sha256(self.root / spec['manifest']) != spec['source_manifest_sha256']:
                raise IntegrityError('Source manifest changed during prediction')
        return {
            'model': name, 'version': self.spec['version'], 'model_sha256': spec['sha256'],
            'probability_attrition': probability, 'threshold': spec['threshold'],
            'prediction': int(probability >= spec['threshold']),
            'status': 'academic_development_only',
            'notice': 'Synthetic-data demonstration; no causal explanation or automatic HR decision.',
        }

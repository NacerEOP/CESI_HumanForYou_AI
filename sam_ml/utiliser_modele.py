"""Minimal entry point: python utiliser_modele.py examples/request_C.json."""
import argparse
import json
from pathlib import Path

from runtime.predictor import Predictor

_predictor = None


def predire(features, modele='A'):
    """Return the frozen probability, threshold and prediction without fitting."""
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor.predict({'model': modele, 'features': features})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requete', type=Path)
    args = parser.parse_args()
    payload = json.loads(args.requete.read_text(encoding='utf-8'))
    # The standard validator rejects extra fields and malformed requests.
    predictor = Predictor()
    print(json.dumps(predictor.predict(payload), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()

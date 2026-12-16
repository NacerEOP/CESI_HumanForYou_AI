"""Read service health; --chat also runs one explicitly fictitious simulation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.services import request_json, ServiceError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chat', action='store_true')
    args = parser.parse_args()
    try:
        health = request_json('http://127.0.0.1:8080/api/health', timeout=10)
        print(json.dumps(health, indent=2, ensure_ascii=False))
        if not all(health['ml'].get('models_ready', {}).get(name) for name in ['A', 'C']):
            print('Lancer le service ML sur 8081 avant de continuer.')
            return 1
        if args.chat:
            payload = json.loads((ROOT/'examples/chat_simulation_A.json').read_text(encoding='utf-8'))
            result = request_json('http://127.0.0.1:8080/api/chat', payload=payload, timeout=120)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            print('Réponse réelle du serveur Ollama local reçue sur un profil fictif.')
        return 0
    except ServiceError:
        print('Vérifier ML:8081, backend:8080, Ollama:11434, puis OLLAMA_MODEL dans integration/.env.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Local example backend: confirmed profile -> frozen ML -> Ollama explanation."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from integration.config import ROOT, Settings
from integration.services import OllamaClient, ServiceError, request_json, strict_json, validate_prediction
from runtime.predictor import InputError, contract, prepare_request

SYSTEM = """Tu es l'assistant francophone du projet académique HumanForYou.
Les données d'origine sont synthétiques et la validation finale n'est pas encore réalisée.
Le backend fournit éventuellement un message DONNEES_SIMULATION : ses nombres sont la référence exacte.
Explique ces nombres sans en inventer d'autres, sans changer le seuil et sans affirmer de cause individuelle.
Sans DONNEES_SIMULATION, aucun score n'a été calculé : ne donne pas de probabilité de départ.
Pour une simulation, demande un profil structuré confirmé dans le formulaire ; n'invente aucun champ.
Ne demande ni nom, identifiant, âge, genre ou statut matrimonial. Une présence n'est pas un temps de travail effectif exact.
Ne prends aucune décision de recrutement, sanction ou licenciement. Réponds brièvement en français.
"""
MAX_BODY = 65536


class Gateway:
    def __init__(self, settings=None):
        self.settings = settings or Settings.load()
        self.spec = contract()
        self.fields = json.loads((ROOT/'integration/feature_schema.json').read_text(encoding='utf-8'))
        self.llm = OllamaClient(self.settings)

    def health(self):
        try:
            ml = request_json(self.settings.ml_url + '/health', timeout=2)
        except ServiceError:
            ml = {'models_ready': {'A': False, 'C': False}}
        return {'service': 'humanforyou-backend', 'ml': ml, 'ollama': self.llm.health()}

    def predict(self, profile):
        if not isinstance(profile, dict) or set(profile) != {'model', 'features', 'confirmed'}:
            raise InputError('Profil attendu : model, features, confirmed.')
        if profile['confirmed'] is not True:
            raise InputError('Le profil structuré doit être confirmé par l’utilisateur.')
        payload = {'model': profile['model'], 'features': profile['features']}
        prepare_request(payload, self.spec)
        result = request_json(self.settings.ml_url + '/predict', payload=payload,
                              timeout=self.settings.ml_timeout, limit=262144)
        return validate_prediction(result, profile['model'], self.spec)

    def chat(self, payload):
        if not isinstance(payload, dict) or not {'message'} <= set(payload) <= {'message', 'history', 'profile'}:
            raise InputError('Champs attendus : message, history optionnel, profile optionnel.')
        text = payload['message']
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise InputError('Message attendu : texte de 1 à 4 000 caractères.')
        history = payload.get('history', [])
        if not isinstance(history, list) or len(history) > 20:
            raise InputError('Historique limité à vingt messages.')
        for item in history:
            if (not isinstance(item, dict) or set(item) != {'role', 'content'}
                    or not isinstance(item['role'], str)
                    or item['role'] not in {'user', 'assistant'}
                    or not isinstance(item['content'], str) or len(item['content']) > 8000):
                raise InputError('Historique utilisateur/assistant invalide.')
        if sum(len(item['content']) for item in history) > 40000:
            raise InputError('Historique trop long.')
        prediction = self.predict(payload['profile']) if 'profile' in payload else None
        messages = [{'role': 'system', 'content': SYSTEM}] + history
        if prediction is not None:
            messages.append({'role': 'system', 'content': 'DONNEES_SIMULATION\n' + json.dumps(prediction, allow_nan=False)})
        messages.append({'role': 'user', 'content': text})
        try:
            answer = self.llm.chat(messages)
        except ServiceError as error:
            error.prediction = prediction
            raise
        return {'answer': answer, 'prediction': prediction, 'response_source': 'ollama',
                'notice': 'Simulation académique ; les nombres de prediction font référence.'}


def make_handler(gateway):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed_origin(self):
            origin = self.headers.get('Origin')
            return origin is None or origin in gateway.settings.origins

        def reply(self, status, payload):
            data = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            origin = self.headers.get('Origin')
            if origin in gateway.settings.origins:
                self.send_header('Access-Control-Allow-Origin', origin)
                self.send_header('Vary', 'Origin')
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            if not self.allowed_origin():
                return self.reply(403, {'error': 'origin_refused'})
            self.send_response(204)
            origin = self.headers.get('Origin')
            if origin:
                self.send_header('Access-Control-Allow-Origin', origin)
                self.send_header('Vary', 'Origin')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            if not self.allowed_origin():
                return self.reply(403, {'error': 'origin_refused'})
            if self.path == '/api/health':
                self.reply(200, gateway.health())
            elif self.path == '/api/schema':
                self.reply(200, {name: {**{key: model[key] for key in ['features', 'dtypes', 'threshold']},
                                       'field_metadata': {c: gateway.fields[c] for c in model['features']}}
                                 for name, model in gateway.spec['models'].items()})
            elif self.path in {'/api/examples/A', '/api/examples/C'}:
                name = self.path[-1]
                self.reply(200, json.loads((ROOT / f'examples/request_{name}.json').read_text(encoding='utf-8')))
            else:
                self.reply(404, {'error': 'not_found'})

        def do_POST(self):
            if not self.allowed_origin():
                return self.reply(403, {'error': 'origin_refused'})
            if self.path not in {'/api/chat', '/api/predict'}:
                return self.reply(404, {'error': 'not_found'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_BODY:
                    return self.reply(413, {'error': 'body_too_large'})
                if self.headers.get_content_type() != 'application/json':
                    return self.reply(415, {'error': 'expected_json'})
                payload = strict_json(self.rfile.read(size))
                if self.path == '/api/chat':
                    result = gateway.chat(payload)
                else:
                    result = {'prediction': gateway.predict(payload), 'response_source': 'ml'}
                self.reply(200, result)
            except (InputError, ValueError, UnicodeError):
                self.reply(422, {'error': 'invalid_request', 'message': 'Requête invalide : vérifier le schéma et confirmer le profil.'})
            except ServiceError as error:
                self.reply(error.status, {'error': error.code, 'message': str(error), 'prediction': error.prediction})
            except Exception:
                self.reply(500, {'error': 'backend_error', 'message': 'Erreur du backend local.'})
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(Gateway()))
    print(f'Backend local : http://127.0.0.1:{args.port}/api/health')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

"""Local JSON service clients, including native non-streaming Ollama chat."""
import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler


class ServiceError(RuntimeError):
    def __init__(self, code, message, status=503, prediction=None):
        super().__init__(message)
        self.code, self.status, self.prediction = code, status, prediction


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise ServiceError('service_redirect_refused', 'Redirection du service local refusée.')


def strict_json(data):
    def invalid(value):
        raise ValueError('Nonfinite JSON number')
    return json.loads(data, parse_constant=invalid)


def request_json(url, *, payload=None, timeout=15, limit=2_000_000):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode('utf-8')
    request = Request(url, data=data, headers={'Content-Type': 'application/json'},
                      method='GET' if payload is None else 'POST')
    try:
        with build_opener(NoRedirect).open(request, timeout=timeout) as response:
            raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ServiceError('response_too_large', 'Réponse du service trop volumineuse.')
        return strict_json(raw)
    except ServiceError:
        raise
    except (HTTPError, URLError, TimeoutError, OSError):
        raise ServiceError('service_unavailable', 'Service local indisponible ou délai dépassé.') from None
    except (ValueError, UnicodeError):
        raise ServiceError('invalid_service_response', 'Réponse JSON du service invalide.') from None


def validate_prediction(result, model, spec):
    if not isinstance(result, dict):
        raise ServiceError('invalid_ml_response', 'Réponse ML invalide.')
    expected = spec['models'][model]
    probability = result.get('probability_attrition')
    if (isinstance(probability, bool) or not isinstance(probability, (float, int))
            or not math.isfinite(probability) or not 0 <= probability <= 1
            or result.get('model') != model or result.get('version') != spec['version']
            or result.get('model_sha256') != expected['sha256']
            or result.get('threshold') != expected['threshold']
            or type(result.get('prediction')) is not int
            or result['prediction'] != int(probability >= expected['threshold'])
            or result.get('status') != 'academic_development_only'):
        raise ServiceError('invalid_ml_response', 'Le résultat ML ne correspond pas au modèle figé.')
    return {key: result[key] for key in ['model', 'version', 'model_sha256',
            'probability_attrition', 'threshold', 'prediction', 'status']}


class OllamaClient:
    def __init__(self, settings):
        self.settings = settings

    def health(self):
        result = {'configured': bool(self.settings.ollama_model), 'reachable': False,
                  'model': self.settings.ollama_model, 'model_available': False}
        try:
            data = request_json(self.settings.ollama_url + '/api/tags', timeout=2)
            names = {item.get('name') for item in data.get('models', []) if isinstance(item, dict)}
            result.update(reachable=True, model_available=self.settings.ollama_model in names)
        except (ServiceError, AttributeError, TypeError):
            pass
        return result

    def chat(self, messages):
        if not self.settings.ollama_model:
            raise ServiceError('ollama_not_configured', 'Renseigner OLLAMA_MODEL dans integration/.env (nom affiché par ollama list).')
        try:
            data = request_json(self.settings.ollama_url + '/api/chat', payload={
                'model': self.settings.ollama_model, 'messages': messages, 'stream': False,
                'options': {'temperature': 0.2}}, timeout=self.settings.ollama_timeout)
        except ServiceError as error:
            raise ServiceError('ollama_unavailable', 'Ollama est indisponible : vérifier le serveur et le modèle installé.') from error
        message = data.get('message') if isinstance(data, dict) else None
        if (not isinstance(message, dict) or message.get('role') != 'assistant'
                or message.get('tool_calls') or not isinstance(message.get('content'), str)
                or not message['content'].strip() or len(message['content']) > 32000
                or data.get('done') is not True):
            raise ServiceError('invalid_ollama_response', 'Ollama ne renvoie pas une réponse texte complète.')
        return message['content']

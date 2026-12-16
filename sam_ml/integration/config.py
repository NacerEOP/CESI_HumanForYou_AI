"""Explicit local configuration; .env is parsed as data, never executed."""
from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
KEYS = {'ML_BASE_URL', 'OLLAMA_BASE_URL', 'OLLAMA_MODEL', 'FRONTEND_ORIGINS',
        'ML_TIMEOUT_SECONDS', 'OLLAMA_TIMEOUT_SECONDS'}


def local_url(value):
    parsed = urlsplit(value)
    if (parsed.scheme not in {'http', 'https'}
            or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in {'', '/'}):
        raise ValueError('Service URLs must be HTTP(S) loopback roots without credentials')
    return value.rstrip('/')


@dataclass(frozen=True)
class Settings:
    ml_url: str = 'http://127.0.0.1:8081'
    ollama_url: str = 'http://127.0.0.1:11434'
    ollama_model: str = ''
    origins: tuple = ('http://127.0.0.1:5173', 'http://localhost:5173')
    ml_timeout: float = 15
    ollama_timeout: float = 90

    def __post_init__(self):
        local_url(self.ml_url)
        local_url(self.ollama_url)
        for origin in self.origins:
            local_url(origin)
        if not 0 < self.ml_timeout <= 120 or not 0 < self.ollama_timeout <= 300:
            raise ValueError('Invalid service timeouts')
        if not isinstance(self.ollama_model, str) or len(self.ollama_model) > 200:
            raise ValueError('Invalid Ollama model name')

    @classmethod
    def load(cls, path=None, environ=None):
        values = {}
        path = Path(path) if path is not None else ROOT / 'integration/.env'
        if path.exists():
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=' not in line:
                    raise ValueError('Configuration must contain KEY=value lines')
                key, value = line.split('=', 1)
                key, value = key.strip(), value.strip()
                if key not in KEYS:
                    raise ValueError('Unknown configuration key')
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                    value = value[1:-1]
                values[key] = value
        environment = os.environ if environ is None else environ
        values.update({key: environment[key] for key in KEYS if key in environment})
        defaults = cls()
        return cls(
            ml_url=local_url(values.get('ML_BASE_URL', defaults.ml_url)),
            ollama_url=local_url(values.get('OLLAMA_BASE_URL', defaults.ollama_url)),
            ollama_model=values.get('OLLAMA_MODEL', '').strip(),
            origins=tuple(x.strip() for x in values.get('FRONTEND_ORIGINS', ','.join(defaults.origins)).split(',') if x.strip()),
            ml_timeout=float(values.get('ML_TIMEOUT_SECONDS', defaults.ml_timeout)),
            ollama_timeout=float(values.get('OLLAMA_TIMEOUT_SECONDS', defaults.ollama_timeout)),
        )

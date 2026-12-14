"""Local backend-to-backend JSON API; intentionally no request/prediction logging."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from runtime.predictor import InputError, IntegrityError, Predictor

MAX_BODY = 65536


def make_handler(predictor):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body):
            encoded = json.dumps(body, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(encoded)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path == '/health':
                ready = {}
                for name in predictor.spec['models']:
                    try:
                        with predictor._lock:
                            predictor._load(name)
                        ready[name] = True
                    except Exception:
                        ready[name] = False
                self.reply(200, {'service': 'sam-ml', 'models_ready': ready})
            elif self.path == '/schema':
                self.reply(200, {
                    name: {key: spec[key] for key in ('features', 'dtypes', 'threshold')}
                    for name, spec in predictor.spec['models'].items()
                })
            else:
                self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/predict':
                return self.reply(404, {'error': 'Not found'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_BODY:
                    return self.reply(413, {'error': 'Body must contain 1..65536 bytes'})
                if self.headers.get_content_type() != 'application/json':
                    return self.reply(415, {'error': 'Content-Type must be application/json'})
                payload = json.loads(self.rfile.read(size))
                self.reply(200, predictor.predict(payload))
            except (ValueError, UnicodeError) as exc:
                # InputError contains only public field names, not personal values.
                message = str(exc) if isinstance(exc, InputError) else 'Invalid JSON request'
                self.reply(422, {'error': message})
            except (FileNotFoundError, IntegrityError):
                self.reply(503, {'error': 'Trusted models unavailable or integrity check failed'})
            except Exception:
                self.reply(500, {'error': 'Prediction failed'})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8081)
    args = parser.parse_args()
    predictor = Predictor()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(predictor))
    print(f'SAM ML listening on http://127.0.0.1:{args.port}; use GET /health')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

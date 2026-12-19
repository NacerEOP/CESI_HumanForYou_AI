"""Serveur local de la seule page de démo ; aucun accès aux données RH."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = (Path(__file__).resolve().parent / "14_Demo_Sans_Widgets.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/14_Demo_Sans_Widgets.html"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(PAGE)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(PAGE)


if __name__ == "__main__":
    print("Démonstration sans widgets : http://127.0.0.1:8867/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8867), Handler).serve_forever()

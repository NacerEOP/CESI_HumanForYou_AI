"""Backend example: python examples/client.py examples/request_A.json"""
import json
import sys
import urllib.request
from pathlib import Path


def predict(features, model='A', base_url='http://127.0.0.1:8081'):
    body = json.dumps({'model': model, 'features': features}, allow_nan=False).encode('utf-8')
    request = urllib.request.Request(
        base_url.rstrip('/') + '/predict', data=body,
        headers={'Content-Type': 'application/json'}, method='POST',
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


if __name__ == '__main__':
    payload = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    print(json.dumps(predict(payload['features'], payload['model']), indent=2))

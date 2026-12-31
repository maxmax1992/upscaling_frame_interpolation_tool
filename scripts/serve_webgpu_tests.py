"""Local-only test host. Serves the shipped browser app and records test exports.

python3 scripts/serve_webgpu_tests.py --port 8770
Fixtures/results live in ignored data/webgpu-tests. No native inference endpoint.
"""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse, unquote

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/webgpu-tests"


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        name = unquote(urlparse(path).path)
        if name.startswith("/fixtures/"):
            return str(DATA / Path(name).name)
        return super().translate_path(path)

    def do_PUT(self):
        name = Path(unquote(urlparse(self.path).path)).name
        if not self.path.startswith("/api/webgpu/") and not self.path.startswith("/results/"):
            self.send_error(404)
            return
        output = DATA / "results" / name
        output.parent.mkdir(parents=True, exist_ok=True)
        remaining = int(self.headers["Content-Length"])
        with output.open("wb") as f:
            while remaining:
                chunk = self.rfile.read(min(remaining, 1024 * 1024))
                if not chunk:
                    self.send_error(400)
                    return
                f.write(chunk)
                remaining -= len(chunk)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"url": "/fixtures/results/" + name}).encode())


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=8770)
    port = args.parse_args().port
    DATA.mkdir(parents=True, exist_ok=True)
    from functools import partial
    print(f"http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=ROOT / "webgpu")).serve_forever()

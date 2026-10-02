#!/usr/bin/env python3
"""Dev server for the WebGPU prototype: static files from the repo root, plus PUT /data/webgpu/<name> so the page
can hand its output to ffmpeg/VMAF. The page itself needs no server-side processing.

    python3 webgpu/serve.py  ->  http://localhost:8765/webgpu/
    open  /webgpu/?src=/samples/bbb_flying_1080p30.mp4&put=web_bbb.mp4   (runs, then PUTs the result)
    python3 webgpu/serve.py --score data/webgpu/web_bbb.mp4               (VMAF/PSNR/SSIM vs the 4K60 ground truth)
"""
import functools, http.server, pathlib, sys, tempfile
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data/webgpu"


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_PUT(self):
        dst = OUT / pathlib.Path(self.path).name  # basename only: nothing outside data/webgpu is writable
        OUT.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(201); self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--score"]:
        sys.path.insert(0, str(ROOT))
        from enhance import measure
        with tempfile.TemporaryDirectory() as tmp:
            measure(sys.argv[2], ROOT / "samples/bbb_flying_2160p60_groundtruth.mp4", Fraction(2), Fraction(60), 3840, 2160, pathlib.Path(tmp))
        sys.exit()
    http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(Handler, directory=ROOT)).serve_forever()

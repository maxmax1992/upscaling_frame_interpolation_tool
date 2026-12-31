"""Independent FFmpeg/FFprobe checks after webgpu/tests.html completes."""
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/webgpu-tests"
RESULTS = DATA / "results"


def probe(path, *args):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", *args, "-of", "json", str(path)]))


def verify(path, count, rate):
    data = probe(path, "-select_streams", "v:0", "-show_streams", "-show_frames")
    stream, frames = data["streams"][0], data["frames"]
    assert len(frames) == count, (path, len(frames), count)
    assert Fraction(stream["r_frame_rate"]) == rate
    time_base = Fraction(stream["time_base"])
    timestamps = [Fraction(f["pts"]) * time_base for f in frames]
    assert all(abs(t - Fraction(i) / rate) <= time_base for i, t in enumerate(timestamps)), path
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True)
    return dict(file=str(path.relative_to(ROOT)), frames=count, rate=str(rate),
                width=stream["width"], height=stream["height"], cfr=True, decode="pass",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def audio_hashes(path):
    return [p["data_hash"] for p in probe(path, "-select_streams", "a:0", "-show_packets", "-show_data_hash", "sha256")["packets"]]


parser=argparse.ArgumentParser()
parser.add_argument('--mode',choices=['quality','fast'],default='quality')
mode=parser.parse_args().mode
prefix='fast-' if mode=='fast' else ''
reports = []
for c in json.loads((DATA / "export-cases.json").read_text()):
    reports.append(verify(RESULTS / (prefix + c["name"] + ".mp4"), c["frames"], Fraction(60000, 1001) if c["name"] == "ntsc30" else Fraction(60)))
portal = RESULTS / ("fused-fixture.mp4" if mode == "fast" else "portal-122_1608p60_25mbps.mp4")
if portal.exists():
    reports.append(verify(portal, 305, Fraction(60000, 1001)))
    assert audio_hashes(portal) == audio_hashes(DATA / "portal-122.mp4"), "Audio packets changed"
    reports[-1]["audioPacketsBitIdentical"] = True
    # A hard black-to-white cut must remain an instantaneous cut, never a blend.
cut = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(RESULTS / (prefix + "cut30.mp4")),
                               "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
assert len(cut) == 24 and all(x < 5 for x in cut[:11]) and all(x > 250 for x in cut[11:])
parity = json.loads((RESULTS / (prefix + "parity.json")).read_text())
assert len(parity["reports"]) == 5
if mode == 'quality':
    assert all(x['mae'] < .01 and x['max'] <= 2 for x in parity['reports'])
else:
    assert all(x['mae'] < .1 and x['max'] <= 16 and x['pixelsOver3'] < .0001 for x in parity['reports'])
report = dict(exports=reports, sceneCut="no blended frames", pixelParity=parity["reports"])
(RESULTS / (prefix + "verification.json")).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

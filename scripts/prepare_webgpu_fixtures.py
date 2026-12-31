"""Make bounded E2E fixtures; optionally include the first 122 frames of a video.

python3 scripts/prepare_webgpu_fixtures.py [portal-source.mp4]
"""
import json
from pathlib import Path
import subprocess
import sys

DEST = Path(__file__).resolve().parents[1] / "data/webgpu-tests"
DEST.mkdir(parents=True, exist_ok=True)
cases = []
for name, rate, n, size, frames, fps, inferences in [
    ("cfr24", "24", 15, "320x180", 38, 60, 28),
    ("cfr25", "25", 10, "320x180", 24, 60, 20),
    ("ntsc30", "30000/1001", 12, "322x178", 24, 60000/1001, 11),
    ("cut30", "30", 12, "320x180", 24, 60, 10),
    ("single30", "30", 1, "320x180", 2, 60, 0),
]:
    vf = "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='gte(n,6)'" if name == "cut30" else "null"
    pattern = "color=black" if name in ("cut30", "single30") else "testsrc2"
    source = f"{pattern}:size={size}:rate={rate}" if pattern.startswith("color") else f"{pattern}=size={size}:rate={rate}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-vf", vf,
                    "-frames:v", str(n), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(DEST / f"{name}.mp4")], check=True)
    cases.append(dict(name=name, file=f"{name}.mp4", frames=frames, fps=fps, inferences=inferences))
(DEST / "export-cases.json").write_text(json.dumps(cases, indent=2))
if len(sys.argv) > 1:
    subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-vf", "setpts=PTS-STARTPTS",
                    "-frames:v", "122", "-c:v", "libx264", "-crf", "0", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "192k", "-t", "5.088417", "-movflags", "+faststart",
                    "-y", str(DEST / "portal-122.mp4")], check=True)

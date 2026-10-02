"""Smoke check for enhance.py: python3 test_enhance.py (needs the ./setup.sh samples, ~1 min on an M3 Max)."""
import re, subprocess, sys, tempfile
from pathlib import Path

from enhance import cuts_from_mafd

ROOT = Path(__file__).parent
S = ROOT / "samples"
# cut detection: dark-scene spike (4), cut out of a moving shot (8.5) and bright cut (25) count; steady motion and the frame after a cut don't
assert cuts_from_mafd("".join(f"lavfi.scd.mafd={x}\n" for x in [0, .1, .1, 4, .1, 3.8, 3.9, 8.5, .1, 9, 10, 9.5, 2, 25, 9, 9])) == [3, 7, 13]
with tempfile.TemporaryDirectory() as d:
    # 30 -> 60 (2x) against the native 4K60 master: quality floor for real and in-between frames
    out = subprocess.run([sys.executable, ROOT / "enhance.py", S / "bbb_flying_1080p30.mp4", "-o", f"{d}/bbb.mp4",
                          "--reference", S / "bbb_flying_2160p60_groundtruth.mp4"], capture_output=True, text=True, check=True).stdout
    vmaf = {k: float(v) for k, v in re.findall(r"(\w+)\s+VMAF\s+([\d.]+)", out)}
    assert vmaf["original"] > 95 and vmaf["interpolated"] > 82, vmaf
    # 24 -> 60 (2.5x phases) on a 1920x800 scope clip: every output frame present, 16:9-box sizing
    subprocess.run([sys.executable, ROOT / "enhance.py", S / "tos_robot_battle_1080p24.mp4", "-o", f"{d}/tos.mp4"], capture_output=True, check=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                            "stream=width,height,nb_read_frames", "-of", "csv=p=0", f"{d}/tos.mp4"], capture_output=True, text=True).stdout.strip()
    assert probe == "3840,1600,600", probe
print("ok", vmaf)

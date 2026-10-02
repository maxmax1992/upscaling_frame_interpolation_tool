#!/usr/bin/env python3
"""FHD -> 4K60 movie enhancer for Apple Silicon (macOS 15.4+), stdlib only.

VideoToolbox frame-rate conversion + MetalFX spatial upscale + hardware HEVC (tools/vtenhance, built on first run),
scene-cut aware, audio copied. ~1.3x realtime for 1080p30 -> 2160p60 on an M3 Max.

    python3 enhance.py movie.mkv                                  # -> movie_2160p60.mp4
    python3 enhance.py movie.mkv --start 600 --duration 30        # try a clip first
    python3 enhance.py clip.mp4 --reference truth_2160p60.mp4     # + VMAF / PSNR / SSIM, original vs in-between frames
"""
import argparse, json, math, os, re, subprocess, sys, tempfile, time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).parent
SRC, BIN = ROOT / "vtenhance.m", ROOT / "tools/vtenhance"
FRAMEWORKS = ["Foundation", "AVFoundation", "VideoToolbox", "CoreMedia", "CoreVideo", "Metal", "MetalPerformanceShaders", "MetalFX", "QuartzCore"]


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def build():
    if not BIN.exists() or BIN.stat().st_mtime < SRC.stat().st_mtime:
        BIN.parent.mkdir(exist_ok=True)
        run(["clang", "-O2", "-fobjc-arc", "-mmacosx-version-min=15.4", *[a for f in FRAMEWORKS for a in ("-framework", f)], SRC, "-o", BIN])


def probe(path):
    j = json.loads(run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,avg_frame_rate,start_time:format=duration",
                        "-of", "json", path], capture_output=True, text=True).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    audio = [s for s in j["streams"] if s["codec_type"] == "audio"]
    start = lambda s: float(s.get("start_time", 0) or 0)
    return (v["width"], v["height"], Fraction(v["avg_frame_rate"]), float(j["format"]["duration"]),
            start(v) - min([start(v)] + [start(a) for a in audio]), bool(audio))


def cuts_from_mafd(text):
    """Shot-start frame indices from scdet's per-frame mafd (mean abs difference to the previous frame, 0..100)."""
    m = [float(x) for x in re.findall(r"lavfi\.scd\.mafd=([\d.]+)", text)]
    # A cut is a one-frame spike above both neighbours. scdet's own score (threshold 10) missed half of them: dark scenes
    # (mafd 2..10) and cuts out of a moving shot. A false cut only repeats one frame; a missed one ghosts two shots together.
    # ponytail: 1.5 tuned on one dark movie; lower it if cuts in near-black scenes still blend
    return [i for i in range(1, len(m)) if m[i] - max(m[i - 1:i + 2:2]) >= 1.5]


def scene_cuts(inp, trim, tmp):
    """Source timestamps (seconds) of the frames that begin a new shot, via ffmpeg scdet on a 480p proxy.

    Timestamps, not frame indices: ffmpeg and vtenhance's AVAssetReader disagree on which frame starts a trimmed clip."""
    log = tmp / "cuts.log"
    run(["ffmpeg", "-v", "error", *trim, "-copyts", "-i", inp, "-map", "0:v:0", "-vf",
         f"scale=480:-2,scdet,metadata=print:key=lavfi.scd.mafd:file={log}", "-f", "null", "-"])
    text = log.read_text()
    pts = re.findall(r"pts_time:([\d.]+)", text)
    return [pts[i] for i in cuts_from_mafd(text)]


def measure(out, ref, r, tgt, w, h, tmp):
    """Full-reference VMAF/PSNR/SSIM; output frame g is an original frame iff g/r is whole."""
    log = tmp / "vmaf.json"
    run(["ffmpeg", "-v", "error", "-i", out, "-i", ref, "-lavfi",
         f"[0:v]setpts=PTS-STARTPTS[d];[1:v]scale={w}:{h}:flags=bicubic,fps={tgt},setpts=PTS-STARTPTS[r];"
         f"[d][r]libvmaf=model=version=vmaf_4k_v0.6.1:feature=name=psnr|name=float_ssim:log_fmt=json:log_path={log}"
         f":n_threads={os.cpu_count()}", "-f", "null", "-"])
    frames = json.loads(log.read_text())["frames"]
    for name, keep in [("all", lambda g: True), ("original", lambda g: g % r.numerator == 0), ("interpolated", lambda g: g % r.numerator)]:
        m = [f["metrics"] for f in frames if keep(f["frameNum"])]
        if m:
            avg = lambda k: sum(x[k] for x in m) / len(m)
            print(f"  {name:13} VMAF {avg('vmaf'):5.2f}   PSNR-Y {avg('psnr_y'):5.2f} dB   SSIM {avg('float_ssim'):.4f}   ({len(m)} frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output", help="default: <input>_<height>p<fps>.mp4 (.mkv also keeps subtitles)")
    ap.add_argument("--fps", type=int, default=60, help="target fps; NTSC sources keep the 1001 family (60 -> 59.94)")
    ap.add_argument("--height", type=int, default=2160, help="fit a 16:9 box this tall (1920x800 scope -> 3840x1600)")
    ap.add_argument("--start", type=float, help="clip start, seconds")
    ap.add_argument("--duration", type=float, help="clip length, seconds")
    ap.add_argument("--quality", type=float, default=0.65, help="HEVC encoder quality 0..1: 0.65 ~ 25 Mbps at 4K60 (~20 GB per 2h), 0.8 ~ 60 Mbps")
    ap.add_argument("--scaler", choices=["metalfx", "lanczos"], default="metalfx", help="upscaler (MetalFX spatial: sharper, ~free)")
    ap.add_argument("--reference", help="ground truth at target res/fps: print VMAF/PSNR/SSIM")
    a = ap.parse_args()

    build()
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no idle sleep mid-movie; ends with this process
    w, h, src_fps, dur, v_offset, has_audio = probe(a.input)
    tgt = Fraction(a.fps) * (Fraction(1000, 1001) if src_fps.denominator == 1001 else 1)
    r = tgt / src_fps
    s = min(a.height * 16 / 9 / w, a.height / h)
    out_w, out_h = round(w * s / 2) * 2, round(h * s / 2) * 2
    if a.start is not None or a.duration is not None:
        dur = min(a.duration or dur, dur - (a.start or 0))
    trim = [*(["-ss", str(a.start)] if a.start else []), *(["-t", str(dur)] if a.duration else [])]
    out = Path(a.output or Path(a.input).with_name(f"{Path(a.input).stem}_{out_h}p{round(float(tgt))}.mp4"))
    total = math.ceil(round(dur * src_fps) * r)
    print(f"{w}x{h}@{float(src_fps):.3f} -> {out_w}x{out_h}@{float(tgt):.3f}, {dur:.0f}s, ~{total} frames -> {out}")

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp, t0 = Path(tmp), time.time()
        cuts = scene_cuts(a.input, trim, tmp)
        (tmp / "cuts.txt").write_text("".join(f"{c}\n" for c in cuts))
        print(f"scene cuts: {len(cuts)} ({time.time() - t0:.0f}s)")

        video = tmp / "video.mov"
        cmd = [BIN, "-in", a.input, "-out", video, "-srcNum", src_fps.numerator, "-srcDen", src_fps.denominator,
               "-dstNum", tgt.numerator, "-dstDen", tgt.denominator, "-width", out_w, "-height", out_h,
               "-cuts", tmp / "cuts.txt", "-quality", a.quality, "-scaler", a.scaler]
        cmd += [*(["-start", a.start] if a.start else []), *(["-duration", dur] if a.duration else [])]
        t1 = time.time()
        print(f"partial video (plays while writing): {video}", flush=True)
        p = subprocess.Popen([str(c) for c in cmd], stderr=subprocess.PIPE, text=True)
        for line in p.stderr:
            if m := re.search(r"out=(\d+) fps=([\d.]+)", line):
                done, fps = int(m[1]), float(m[2])
                eta = (total - done) / fps if fps else 0
                print(f"\r  {done}/{total} frames  {fps:.1f} fps  {float(fps / tgt):.2f}x realtime  ETA {eta / 3600:.0f}h{eta % 3600 / 60:02.0f}m ",
                      end="", flush=True)
            elif not line.startswith("done"):
                print(line, end="", file=sys.stderr)
        if p.wait():
            sys.exit(f"vtenhance failed ({p.returncode})")
        print("\nmuxing audio", flush=True)

        # audio: stream copy (subtitles too for .mkv); AAC fallback when the codec doesn't fit the container
        mux = ["ffmpeg", "-v", "error", "-y", "-itsoffset", str(v_offset if not trim else 0), "-i", video, *trim, "-i", a.input,
               "-map", "0:v", "-map", "1:a?", *(["-map", "1:s?", "-c:s", "copy"] if out.suffix == ".mkv" else []),
               "-c:v", "copy", "-tag:v", "hvc1", "-movflags", "+faststart"]
        try:
            run([*mux, "-c:a", "copy", out], stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            run([*mux, "-c:a", "aac", "-b:a", "320k", out])
        secs = time.time() - t0
        print(f"done in {secs / 60:.1f} min ({dur / secs:.2f}x realtime, video {time.time() - t1:.0f}s) -> {out} "
              f"({out.stat().st_size / 1e9:.2f} GB)")
        if a.reference:
            measure(out, a.reference, r, tgt, out_w, out_h, tmp)


if __name__ == "__main__":
    main()

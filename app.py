# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "uvicorn"]
# ///
"""Movie enhancer: RIFE frame interpolation + Real-ESRGAN super-resolution, e.g. 1080p24 -> 4K60.

Run: uv run app.py  ->  http://localhost:8000
"""
import functools, hashlib, json, math, os, queue, re, shutil, subprocess, sys, threading, time, uuid
from fractions import Fraction
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from enhance import cuts_from_mafd

ROOT = Path(__file__).parent
TOOLS, UPLOADS, JOBS = ROOT / "tools", ROOT / "data/uploads", ROOT / "data/jobs"
WEBGPU, SAMPLES, WOUT = ROOT / "webgpu", ROOT / "samples", ROOT / "data/webgpu"  # browser pipeline: pages, test clips, saved outputs
RIFE = TOOLS / "rife/rife-ncnn-vulkan"
ESRGAN = TOOLS / "realesrgan/realesrgan-ncnn-vulkan"
# OpenProteus: open Topaz-Proteus-style live-action model (from REAL Video Enhancer); animevideov3 for animation
# metalfx (MetalFX spatial) runs inside the apple-frc engine only; the neural models only in the RIFE/none chunk pipeline
SR_SCALE = {"metalfx": 1, "2x_OpenProteus_Compact_i2_70K": 2, "realesr-animevideov3": 2, "realesrgan-x4plus": 4, "realesrgan-x4plus-anime": 4, "lanczos": 1}
CHUNK = 96  # source frames per chunk: bounds temp disk (~3 GB of PNGs, ~10 GB with x4 models) and is the resume granularity
# ponytail: BT.709 SDR assumed on decode+encode; HDR/BT.2020 sources need zscale tonemapping.
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]

for d in (UPLOADS, JOBS, WOUT):
    d.mkdir(parents=True, exist_ok=True)


def vfi_models():
    natural = lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)]  # v4.26 > v4.9
    return ["apple-frc", "none"] + sorted((p.name for p in (TOOLS / "rife").glob("rife-v4*")), key=natural, reverse=True)


# ---------------------------------------------------------------- jobs
class Cancelled(Exception):
    pass


jobs: dict[str, dict] = {}
work: queue.Queue[str] = queue.Queue()
current = {"proc": None}  # ponytail: one worker, one GPU; a job pool only pays off with more GPUs


def save(job):
    d = JOBS / job["id"]
    d.mkdir(exist_ok=True)
    (d / "job.tmp").write_text(json.dumps(job, indent=1))
    (d / "job.tmp").replace(d / "job.json")


def sh(job, cmd, stdout=subprocess.DEVNULL):
    p = current["proc"] = subprocess.Popen([str(c) for c in cmd], stdout=stdout, stderr=subprocess.PIPE, text=True)
    _, err = p.communicate()
    if job["status"] == "cancelled":
        raise Cancelled
    if p.returncode:
        raise RuntimeError(f"{Path(str(cmd[0])).name} exited {p.returncode}: {err[-1500:]}")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    return s["width"], s["height"], Fraction(s["avg_frame_rate"]), float(j["format"]["duration"])


# ---------------------------------------------------------------- pipeline
def process(job):
    d = JOBS / job["id"]
    w, h, src_fps, dur = probe(job["input"])
    # NTSC sources (23.976, 29.97) keep the 1001 family: 60 -> 59.94
    tgt = Fraction(job["fps"]) * (Fraction(1000, 1001) if src_fps.denominator == 1001 else 1)
    r = tgt / src_fps                       # output frames per source frame, e.g. 5/2 for 24->60
    K = max(1, CHUNK // r.denominator) * r.denominator  # chunk starts land on whole output frames
    look = r.denominator if job["vfi"] != "none" else 0  # lookahead frames, keeps K+look times r integral
    s = min(job["height"] * 16 / 9 / w, job["height"] / h)  # fit a 16:9 box: 1920x800 scope -> 3840x1600
    out_w, out_h = round(w * s / 2) * 2, round(h * s / 2) * 2
    job.update(src=f"{w}x{h}@{float(src_fps):.3f}", dst=f"{out_w}x{out_h}@{float(tgt):.3f}",
               total=math.ceil(math.ceil(dur * src_fps) * r), ratio=str(r))
    job.setdefault("timings", {})

    if (d / "output.mp4").exists():  # retry after a failed measure step
        return measure(job, d, r, tgt, out_w, out_h) if job.get("reference") else None
    if job["vfi"] == "apple-frc":
        return run_enhance(job, d, r, tgt, out_w, out_h)
    cuts = scene_cuts(job, d, src_fps) if job["vfi"] != "none" else set()

    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", job["input"], "-map", "0:v:0",
                            "-vf", f"fps={src_fps},scale=in_color_matrix=bt709,format=rgb24",
                            "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    fsize, buf, c, t0, made = w * h * 3, [], 0, time.time(), 0
    try:
        while True:
            while len(buf) < K + look and len(f := dec.stdout.read(fsize)) == fsize:
                buf.append(f)
            real = min(K, len(buf))
            if not real:
                break
            seg = d / f"seg_{c:05d}.mp4"
            if not seg.exists():  # resume: finished chunks are skipped
                frames = buf[:K + look] + [buf[-1]] * (K + look - len(buf)) if look else buf[:real]
                shot_starts = {i for i in range(len(frames)) if c * K + i in cuts}
                run_chunk(job, d, frames, math.ceil(real * r), r, tgt, (w, h, out_w, out_h), seg, shot_starts)
                made += math.ceil(real * r)
            del buf[:K]
            c += 1
            job["done"] = min(job["total"], int(c * K * r))
            job["speed"] = round(made / (time.time() - t0), 2) if made else None  # output frames/s this run
            job["eta"] = round((job["total"] - job["done"]) / job["speed"]) if made else None
            save(job)
            if job["status"] == "cancelled":
                raise Cancelled
    finally:
        dec.kill()

    job["stage"] = "muxing"
    save(job)
    segs = sorted(d.glob("seg_*.mp4"))
    (d / "segments.txt").write_text("".join(f"file '{p.name}'\n" for p in segs))
    # ponytail: audio re-encoded to AAC for browser playback; subtitles dropped. Use -c:a copy + .mkv for archival.
    sh(job, ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", d / "segments.txt", "-i", job["input"],
             "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
             "-movflags", "+faststart", d / "output.tmp.mp4"])
    (d / "output.tmp.mp4").replace(d / "output.mp4")
    for p in segs:
        p.unlink()
    job.update(done=job["total"], eta=0)
    if job.get("reference"):
        measure(job, d, r, tgt, out_w, out_h)
    job["stage"] = "done"


def run_enhance(job, d, r, tgt, out_w, out_h):
    """Fast path: enhance.py (VideoToolbox FRC + Metal Lanczos + hardware HEVC) in one pass, no chunks/resume."""
    job["stage"], t = "scene detect", time.time()
    p = current["proc"] = subprocess.Popen(
        [sys.executable, ROOT / "enhance.py", job["input"], "-o", d / "output.tmp.mp4", "--fps", str(job["fps"]), "--height", str(job["height"]),
         "--scaler", job["sr"]],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # text mode turns the \r progress updates into lines
    tail = []
    for line in p.stdout:
        tail = (tail + [line])[-20:]
        if m := re.search(r"(\d+)/\d+ frames\s+([\d.]+) fps", line):
            job.update(stage="enhance", done=int(m[1]), speed=float(m[2]), eta=round((job["total"] - int(m[1])) / max(float(m[2]), 0.1)))
            save(job)
        elif line.startswith("partial video"):
            job["partial"] = line.split(": ", 1)[1].strip()
        elif line.startswith(("scene cuts", "muxing")):
            job["stage"] = "enhance" if line.startswith("scene") else "muxing"
            save(job)
    if job["status"] == "cancelled":
        raise Cancelled
    if p.wait():
        raise RuntimeError("enhance.py failed: " + "".join(tail)[-1500:])
    (d / "output.tmp.mp4").replace(d / "output.mp4")
    job.update(done=job["total"], eta=0, timings={"enhance": round(time.time() - t, 1)})
    if job.get("reference"):
        measure(job, d, r, tgt, out_w, out_h)
    job["stage"] = "done"


def scene_cuts(job, d, src_fps):
    """Source frame indices that start a new shot (ffmpeg scdet on a 480p proxy)."""
    log, tmp = d / "mafd.txt", d / "mafd.tmp"
    if not log.exists():
        tmp.touch()
        timed(job, "scene detect", ["ffmpeg", "-v", "error", "-i", job["input"], "-map", "0:v:0", "-vf",
                                    f"fps={src_fps},scale=480:-2,scdet,metadata=print:key=lavfi.scd.mafd:file={tmp}",
                                    "-f", "null", "-"])
        tmp.replace(log)
    return set(cuts_from_mafd(log.read_text()))


def timed(job, stage, cmd):
    job["stage"] = stage
    t = time.time()
    sh(job, cmd)
    job["timings"][stage] = round(job["timings"].get(stage, 0) + time.time() - t, 1)


def run_chunk(job, d, frames, n_keep, r, tgt, dims, seg, shot_starts):
    w, h, out_w, out_h = dims
    tmp = d / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    src, vfi, sr = tmp / "in", tmp / "vfi", tmp / "sr"
    for p in (src, vfi, sr):
        p.mkdir(parents=True)
    hdr = b"P6\n%d %d\n255\n" % (w, h)
    for i, f in enumerate(frames):  # PPM = header + raw rgb24, readable by both ncnn tools and ffmpeg
        (src / f"{i + 1:08d}.ppm").write_bytes(hdr + f)

    # 1) frame interpolation at source resolution (RIFE's sweet spot); output i sits at source position i/r
    if job["vfi"] == "none":
        for g in range(n_keep):  # baseline: repeat frames
            os.link(src / f"{int(g / r) + 1:08d}.ppm", vfi / f"{g + 1:08d}.ppm")
    else:
        timed(job, "interpolate", [RIFE, "-i", src, "-o", vfi, "-m", TOOLS / "rife" / job["vfi"],
                                   "-n", int(len(frames) * r), "-f", "%08d.png", "-j", "2:2:8"])
        for g in range(n_keep, int(len(frames) * r)):  # drop lookahead outputs, they belong to the next chunk
            (vfi / f"{g + 1:08d}.png").unlink()
        for g in range(n_keep):  # an in-between frame spanning a cut is a ghosted blend -> nearest real frame instead
            pos = g / r
            if pos != int(pos) and int(pos) + 1 in shot_starts:
                sh(job, ["ffmpeg", "-y", "-v", "error", "-i", src / f"{round(pos) + 1:08d}.ppm", vfi / f"{g + 1:08d}.png"])
    # 2) super-resolution
    # ponytail: SR runs on r x frames (VFI first); SR-first is ~2x cheaper but needs RIFE at 4K (-u). Measure both.
    out = vfi
    if job["sr"] != "lanczos":
        timed(job, "upscale", [ESRGAN, "-i", vfi, "-o", sr, "-n", job["sr"], "-s", SR_SCALE[job["sr"]],
                               "-f", "png", "-m", TOOLS / "realesrgan/models"])
        out = sr
    # 3) encode; lanczos normalises any model scale (x2/x4) to the target size
    ext = next(out.iterdir()).suffix
    timed(job, "encode", ["ffmpeg", "-y", "-v", "error", "-framerate", tgt, "-i", out / f"%08d{ext}",
                          "-vf", f"scale={out_w}:{out_h}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p",
                          "-c:v", "libx265", "-preset", "fast", "-crf", "16", "-x265-params", "log-level=error",
                          *COLOR, "-tag:v", "hvc1", tmp / "seg.mp4"])
    # preview: input (lanczos) | output, centre crop at 1:1 output pixels
    sh(job, ["ffmpeg", "-y", "-v", "error", "-i", src / "00000001.ppm", "-i", out / f"00000001{ext}", "-filter_complex",
             f"[0]scale={out_w}:{out_h}:flags=lanczos,crop=960:540[a];[1]scale={out_w}:{out_h}:flags=lanczos,crop=960:540[b];"
             "[a][b]hstack", "-q:v", "3", d / "preview.jpg"])
    (tmp / "seg.mp4").replace(seg)
    shutil.rmtree(tmp)


def measure(job, d, r, tgt, out_w, out_h):
    """Full-reference VMAF/PSNR/SSIM vs ground truth, split into original vs interpolated (in-between) frames."""
    job["stage"] = "measuring"
    save(job)
    log = d / "vmaf.json"
    sh(job, vmaf_cmd(d / "output.mp4", job["reference"], log, out_w, out_h, tgt))
    frames = json.loads(log.read_text())["frames"]
    job["metrics"] = summarize(frames, r)


def vmaf_cmd(out, ref, log, out_w, out_h, tgt):
    graph = (f"[0:v]setpts=PTS-STARTPTS[d];[1:v]scale={out_w}:{out_h}:flags=bicubic,fps={tgt},setpts=PTS-STARTPTS[r];"
             f"[d][r]libvmaf=model=version=vmaf_4k_v0.6.1:feature=name=psnr|name=float_ssim"
             f":log_fmt=json:log_path={log}:n_threads={os.cpu_count()}")
    return ["ffmpeg", "-v", "error", "-i", out, "-i", ref, "-lavfi", graph, "-f", "null", "-"]


def summarize(frames, r):
    # output frame g sits at source position g/r, which is an original frame iff r.numerator divides g
    groups = {"all": lambda g: True, "original": lambda g: g % r.numerator == 0,
              "interpolated": lambda g: g % r.numerator != 0}
    res = {}
    for name, keep in groups.items():
        sel = [f["metrics"] for f in frames if keep(f["frameNum"])]
        if sel:
            res[name] = {k: round(sum(m[k] for m in sel) / len(sel), 3) for k in ("vmaf", "psnr_y", "float_ssim")}
            res[name]["frames"] = len(sel)
    return res


def worker():
    while True:
        job = jobs[work.get()]
        if job["status"] != "queued":
            continue
        job.update(status="running", error=None)
        save(job)
        try:
            process(job)
            job["status"] = "done"
        except Cancelled:
            pass
        except Exception as e:
            job.update(status="failed", error=str(e)[-2000:])
        current["proc"] = None
        save(job)


# ---------------------------------------------------------------- web
app = FastAPI()


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/api/models")
def models():
    return {"sr": list(SR_SCALE), "vfi": vfi_models()}


@app.put("/api/upload")
async def upload(request: Request, name: str):
    uid = uuid.uuid4().hex[:12] + re.sub(r"[^\w.]", "", Path(name).suffix)[:8].lower()
    with open(UPLOADS / uid, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    return {"id": uid, "name": name}


def upload_path(uid):
    p = UPLOADS / str(uid)
    if not re.fullmatch(r"[0-9a-f]{12}(\.\w+)?", uid) or not p.is_file():
        raise HTTPException(400, f"unknown upload {uid}")
    return str(p)


@app.post("/api/jobs")
def create(body: dict):
    if body.get("sr") not in SR_SCALE or body.get("vfi") not in vfi_models():
        raise HTTPException(400, "unknown model")
    fast = body["vfi"] == "apple-frc"
    if (fast and body["sr"] not in ("metalfx", "lanczos")) or (not fast and body["sr"] == "metalfx"):
        raise HTTPException(400, "apple-frc pairs with metalfx or lanczos; metalfx needs apple-frc")
    job = {"id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4], "name": str(body.get("name", ""))[:200],
           "input": upload_path(body.get("input")),
           "reference": upload_path(body["reference"]) if body.get("reference") else None,
           "sr": body["sr"], "vfi": body["vfi"], "fps": int(body.get("fps", 60)), "height": int(body.get("height", 2160)),
           "status": "queued", "stage": "queued", "done": 0, "total": 0, "created": time.time()}
    job["output"] = str(JOBS / job["id"] / "output.mp4")
    jobs[job["id"]] = job
    save(job)
    work.put(job["id"])
    return job


@app.get("/api/jobs")
def list_jobs():
    return sorted(jobs.values(), key=lambda j: -j["created"])


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    job = jobs.get(jid) or {}
    if job.get("status") in ("queued", "running"):
        running = job["status"] == "running"
        job["status"] = "cancelled"
        save(job)
        if running and current["proc"]:
            current["proc"].kill()
    return job


@app.post("/api/jobs/{jid}/retry")
def retry(jid: str):  # also resumes a cancelled/failed job from its last finished chunk
    job = jobs[jid]
    if job["status"] in ("cancelled", "failed"):
        job["status"] = "queued"
        save(job)
        work.put(jid)
    return job


# ---------------------------------------------------------------- /webgpu: in-browser pipeline + three-way comparison
@app.get("/webgpu")
def webgpu_compare():
    return FileResponse(WEBGPU / "compare.html")


@app.get("/webgpu/enhance")
def webgpu_enhance():
    return FileResponse(WEBGPU / "index.html")


@app.put("/api/webgpu/{name}")
async def webgpu_save(request: Request, name: str):
    """The browser pipeline hands over its finished file; the query string (ratio, fps, mbps) is kept beside it."""
    name = re.sub(r"[^\w.-]", "_", Path(name).name)[:120]
    if not name.endswith(".mp4"):
        raise HTTPException(400, "name must end in .mp4")
    with open(WOUT / name, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    (WOUT / f"{name}.json").write_text(json.dumps(dict(request.query_params)))
    return {"url": f"/webgpu/out/{name}"}


SERVED = {"/samples/": SAMPLES, "/webgpu/out/": WOUT, "/jobs/": JOBS, "/uploads/": UPLOADS}


def local(url):
    """Path of a video this app serves; anything outside the served folders is refused."""
    for prefix, base in SERVED.items():
        if url.startswith(prefix):
            p = (base / url[len(prefix):]).resolve()
            if p.is_file() and p.is_relative_to(base.resolve()):
                return p
    raise HTTPException(400, f"unknown video {url}")


@functools.lru_cache(maxsize=512)
def probed(path, mtime):  # mtime only keys the cache: a rewritten file is probed again
    return probe(path)


@app.get("/api/webgpu")
def webgpu_videos():
    """Every video the comparison page can show: test clips, saved browser/CLI outputs, finished jobs."""
    vids = [(f"sample · {p.name}", f"/samples/{p.name}", {}) for p in sorted(SAMPLES.glob("*.mp4"))]
    for p in sorted(WOUT.glob("*.mp4")):
        side = p.with_name(p.name + ".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        vids.append((f"{meta.pop('label', 'browser')} · {p.name}", f"/webgpu/out/{p.name}", meta))
    vids += [(f"job · {j['name']} · {j['vfi']}+{j['sr']}", f"/jobs/{j['id']}/output.mp4", {"ratio": j.get("ratio"), "fps": j.get("speed")})
             for j in list_jobs() if j["status"] == "done"]
    out = []
    for label, url, meta in vids:
        try:
            p = local(url)
            w, h, rate, dur = probed(p, p.stat().st_mtime)
        except (HTTPException, subprocess.CalledProcessError, KeyError, IndexError, ZeroDivisionError):
            continue  # output deleted or not a playable video
        out.append({"label": label, "url": url, "w": w, "h": h, "rate": float(rate), "frames": round(dur * rate), **meta})
    return out


@app.get("/api/webgpu/metrics")
def webgpu_metrics(video: str, ref: str, ratio: str = "1"):
    """VMAF/PSNR/SSIM of one served video against another (the reference is scaled and resampled to match). Cached on disk."""
    out, truth = local(video), local(ref)
    try:
        r = Fraction(ratio)
    except (ValueError, ZeroDivisionError):
        raise HTTPException(400, f"bad ratio {ratio}")
    w, h, rate, _ = probe(out)
    key = hashlib.sha1(f"{out}|{out.stat().st_mtime}|{truth}|{truth.stat().st_mtime}".encode()).hexdigest()[:16]
    log = WOUT / f"metrics_{key}.json"
    if not log.exists():
        tmp = log.with_suffix(".tmp")
        p = subprocess.run([str(c) for c in vmaf_cmd(out, truth, tmp, w, h, rate)], capture_output=True, text=True)
        if p.returncode:
            raise HTTPException(500, p.stderr[-1000:])
        tmp.replace(log)
    return summarize(json.loads(log.read_text())["frames"], r)


app.mount("/webgpu/out", StaticFiles(directory=WOUT), name="webgpu-out")
app.mount("/samples", StaticFiles(directory=SAMPLES, check_dir=False), name="samples")
app.mount("/jobs", StaticFiles(directory=JOBS), name="jobs")
app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")  # originals for the side-by-side player
app.mount("/webgpu", StaticFiles(directory=WEBGPU), name="webgpu-assets")  # RIFE modules and model, after specific routes

for f in sorted(JOBS.glob("*/job.json")):
    j = json.loads(f.read_text())
    jobs[j["id"]] = j
    j.setdefault("output", str(f.parent / "output.mp4"))
    if j["status"] in ("queued", "running"):  # resume after restart
        j["status"] = "queued"
        work.put(j["id"])
threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

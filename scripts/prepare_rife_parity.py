"""Prepare independent PyTorch pixel oracles for the two reported rock artifacts.

Usage: data/webgpu-export/bin/python scripts/prepare_rife_parity.py SOURCE.mp4
"""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from export_rife_webgpu import load_model, ROOT

torch.set_num_threads(4)
model = load_model()
dest = ROOT / "data/webgpu-tests"
dest.mkdir(parents=True, exist_ok=True)
cases = []
with torch.inference_mode():
    for index, phases in [(65, [.2, .4, .6, .8]), (75, [.6])]:
        frames = []
        for n in [index, index + 1]:
            # Exact decoded RGB inputs, independent of browser YUV conversion.
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", sys.argv[1],
                "-vf", f"select=eq(n\\,{n}),scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgba",
                "-frames:v", "1", "-f", "rawvideo", "-"])
            (dest / f"input-{n}.rgba").write_bytes(raw)
            rgb = np.frombuffer(raw, np.uint8).reshape(804, 1920, 4)[:, :, :3].copy()
            frames.append(F.pad(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255, (0, 0, 0, 28)))
        for t in phases:
            started = time.perf_counter()
            prediction = model(*frames, torch.tensor([[[[t]]]]))[0, :, :804, :1920].permute(1, 2, 0).numpy()
            rgb = np.rint(np.clip(prediction, 0, 1) * 255).astype(np.uint8)
            rgba = np.concatenate((rgb, np.full((804, 1920, 1), 255, np.uint8)), 2)
            name = f"oracle-{index}-{int(t * 10)}.rgba"
            (dest / name).write_bytes(rgba.tobytes())
            case = dict(index=index, timestep=t, width=1920, height=804, oracle=name, secs=time.perf_counter()-started)
            cases.append(case)
            print(case, flush=True)
(dest / "parity-cases.json").write_text(json.dumps(cases, indent=2))

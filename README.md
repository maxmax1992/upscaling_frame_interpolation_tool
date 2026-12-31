# Video 4K60 enhancer

Turns 1080p video into 4K at 60 frames per second. `app.py` is the native macOS version, and `webgpu/` runs in the browser.

```bash
./setup.sh      # downloads the tools and the sample clips
uv run app.py   # http://localhost:8000
```

## Deletion log

**2026-12-31** (to free disk space). None of it was in Git.

- `samples/`, `tools/rife/`, `tools/realesrgan/`: `setup.sh` downloads them again, except the clip `tos_action_4m30_1080p24.mp4`.
- `data/jobs/`, `data/webgpu/`, `data/webgpu-optimization/`: rendered output.
- `data/webgpu-export/`, `data/webgpu-model-source/`: Python environment and model source for the ONNX export. `docs/research/rife-webgpu-validation.md` has the setup steps.
- `data/webgpu-tests/`: videos and raw frames. The JSON results stay on the original Mac.
- `data/uploads/`: 5 copies of the sample clips.

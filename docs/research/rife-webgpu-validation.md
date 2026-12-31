# RIFE 4.26 in the browser

Implemented and checked on 2026-10-02, Apple M3 Max, Codex in-app Chromium.
The `webgpu/index.html` entry point uses RIFE 4.26 through ONNX Runtime Web
1.30.0's WebGPU execution provider. Fast mode estimates motion at one quarter
of the source width and height with mixed precision, then warps the original
full-resolution textures in a fused FP32 shader. Quality mode retains the
original full-resolution FP32 model. The measurements below describe the
original Quality port; the subsequent performance work is documented in
`rife-webgpu-performance.md`. The old
block matcher is removed. Decode, inference, FSR1 upscale/sharpening, hardware
encode and MP4 muxing all execute in the browser. The local Python application
only serves assets and optionally saves the finished MP4.

## Implementation

- `webgpu/pipeline.js`: the existing YUV conversion, rational CFR schedule,
  source-frame passthrough, scene-cut holds, FSR1 and encoder.
- `webgpu/rife.js`: GPU texture-to-planar packing, RIFE session, GPU output
  unpacking, resource cleanup, model integrity check and measured timings.
- `webgpu/models/`: the 22.8 MB Quality and 11.5 MB Fast ONNX graphs, SHA-256 manifests and MIT license.
- `scripts/export_rife_webgpu.py`: pinned official checkpoint download, strict
  inference-weight loading, dynamic ONNX export and numerical checks.

Quality mode uses all five refinement stages at scales 16, 8, 4, 2, 1. Frames are
zero-padded on the right/bottom to multiples of 64 and cropped after inference.
The timestep remains an input, so 24-to-60 conversion uses .2/.4/.6/.8 rather
than repeated midpoint interpolation. Decoded frames, model inputs and model
output stay on the same GPU device; only the decoded YUV upload and final
encoder/muxer cross the browser APIs. CPU execution-provider fallback is disabled.

The exporter follows the [official RIFE 4.26 checkpoint](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e)
and the [ONNX Runtime GPU tensor API](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html).
The archive and graph hashes are recorded in `webgpu/models/rife-v4.26.json`.

## A bug caught by validation

The first browser export completed and decoded correctly, but its pixel test
failed: mean absolute error against PyTorch was 1.594 levels on the 0–255 scale,
with a repeating texture on the rock. CPU ONNX on the same input differed by
only 0.000033 levels, isolating the problem to the browser GPU path. Explicitly
setting `preferredLayout: 'NCHW'` fixed it. The default/implicit layout must not
be restored without rerunning the pixel tests. Subsequent operator-by-operator checks localized the first divergence to the
15-channel, stride-2 convolution at the start of block0. Appending one zero
input channel and zero weights restored FP32 parity with NHWC. Fast mode
includes that equivalent padding; Quality mode retains NCHW.

## Evidence

The tests use the actual modules imported by the application. No native
inference service is available to the browser test host.

| Check | Result |
|---|---|
| PyTorch versus CPU ONNX, two shapes and four timesteps | 8 checks passed; metrics in model manifest |
| WebGPU versus independent PyTorch, 1920×804 real images | 5 checks passed, phases .2/.4/.6/.8 and both reported rock-artifact pairs |
| Largest real-image mean absolute pixel difference | 0.000055 on the 0–255 scale |
| Largest individual pixel difference | 1; over 99.99% of channel values identical |
| 24→60, 25→60 and 29.97→59.94 exports | Expected frame and inference counts |
| Size requiring padding in both dimensions | 322×178 input passed |
| Hard black-to-white cut | Nearest endpoint, no blended cut frames |
| Single-frame video | Two held frames, no model inference |
| Multiple jobs in one page, invalid input then recovery | Passed |
| Portal file picker → Enhance → Download/Save | 122 source frames → 305 output frames, 3840×1608 at 60000/1001 fps |

The isolated application run took **54.57 seconds including model setup**,
54.24 seconds in the processing loop: **5.62 output fps / 0.094× real time**.
It performed 228 RIFE inferences, with the remaining frames supplied by original
frames and endpoint holds. An earlier run while the native regression checks
were also active took 62.46 seconds. These measurements are for this 5.09-second
clip; they are not a full-movie estimate. Timing evidence is in
`data/webgpu-tests/results/application-run.json`.

The independent `verify_webgpu_exports.py` script checks every output timestamp,
complete decode, frame counts, resolution, the hard-cut pixels, and identical
AAC packet hashes. Detailed machine-readable results live in
`data/webgpu-tests/results/{parity,export-suite,verification}.json`.

The seven portal cut-detector decisions are preserved: source indices
42, 58, 72, 85, 95, 97 and 106. Some are illumination spikes, as established in
the earlier audit; replacing that detector is separate from porting RIFE.

The approved native NCNN sample and browser MP4 are visually compared in the
review artifacts. They are not expected to be byte-identical: their RGB input
conversion, inference precision and encoder runs differ. The numerical oracle
test deliberately uses identical RGB inputs on both PyTorch and WebGPU to
isolate inference correctness from those differences.

## Reproduce

The model is already bundled; ordinary use requires no Python ML dependencies:

```sh
uv run app.py
# Open http://127.0.0.1:8000/webgpu/enhance
```

To rerun browser checks:

```sh
python3 scripts/prepare_webgpu_fixtures.py /path/to/portal-source.mp4
python3 scripts/serve_webgpu_tests.py --port 8771
# Open http://127.0.0.1:8771/tests.html and run export checks.
```

To reproduce the model and independent pixel oracles:

```sh
uv venv data/webgpu-export --python 3.12
uv pip install --python data/webgpu-export/bin/python torch==2.8.0 onnx==1.19.0 onnxruntime==1.23.2 pillow
data/webgpu-export/bin/python scripts/export_rife_webgpu.py
data/webgpu-export/bin/python scripts/prepare_rife_parity.py /path/to/portal-source.mp4
# In tests.html, run Compare with PyTorch, then Run export checks.
python3 scripts/verify_webgpu_exports.py
```

The browser tests require the local test host for fixture reads and result
writes. `tests.html` is excluded from the public deployment.

## Limits

This is an offline export tool, not real-time playback enhancement. Full-resolution FP32 RIFE
is substantially slower than the old approximate block matcher. Do not reuse
the predecessor's 97–132 fps performance claims. Performance varies with GPU,
source dimensions and competing workloads.

Only this Mac/browser combination has been exercised. The existing constraints
remain: 8-bit 4:2:0 SDR and constant frame rate, complete output retained in RAM,
no HDR conversion, no full-movie memory/throughput claim. The Fast model download is 11.5 MB; Quality downloads 22.8 MB. Both also use the pinned browser runtime.

## Initial Quality deployment (before Fast mode)

Deployed on 2026-10-02 to [video-4k60-webgpu.vercel.app](https://video-4k60-webgpu.vercel.app/),
deployment `dpl_ErQiNgn8TGG7TFrLmXpSzZyF5KY8`. All six published application/model
assets were fetched from the production alias and matched their local SHA-256
hashes. The local test/comparison pages return 404 on production. Asset evidence
is recorded in `data/webgpu-tests/results/vercel-deployment.json`.

The production page also completed the same 122-frame portal file through its
file picker and Download button: 305 frames at 3840×1608 / 60000/1001 fps, 228
RIFE inferences, NCHW layout, GPU-buffer output, CPU fallback disabled, and no
console errors. The downloaded MP4 passed full decode, every timestamp check,
and identical AAC packet hashes. This run took 33.53 seconds processing
(9.10 output fps), 36.47 seconds including cold setup/download. These are
client-device timings; Vercel serves the files and does not perform inference.

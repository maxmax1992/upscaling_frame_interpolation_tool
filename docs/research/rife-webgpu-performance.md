# End-to-end RIFE performance work

Target: the exact portal source in Downloads (266.490703 seconds, 1920×804,
24000/1001 fps) must produce a finished 3840×1608, 60000/1001 fps HEVC MP4
in no more than 266.490703 seconds on this M3 Max. Model setup and mux
finalization count. Microbenchmark inference FPS is not this acceptance test.

## Changes

Fast is an explicit quality/speed choice. It uses the original RIFE 4.26
weights and all five refinement stages, with motion estimated at 1/4 width
and height, mixed-precision convolutions, and FP32 warp coordinates. It is
not numerically identical to full-resolution Quality mode. Quality remains
available in the selector and retains the original full-resolution FP32 graph.

The first Conv in block0 takes 15 channels. ORT 1.30's NHWC execution on this
Apple GPU produced large errors at that operator, while the preceding Resize
and all head layers matched the CPU reference. Appending one zero channel
and zero weights makes the convolution equivalent while avoiding that issue.
The full-resolution FP32 workaround differed from the independent PyTorch
oracle by a mean 0.000036/255 and maximum 1/255 on the investigated frame.

The Fast ONNX graph returns only four flow channels and a mask logit at the
small motion resolution. A dedicated WebGPU shader upsamples those fields,
applies sigmoid, and bilinearly warps/blends the original endpoint textures.
This avoids full-size inference tensors and preserves original image detail.
The same FSR1 EASU/RCAS and hardware encoder then produce the 4K output.

Captured inference graphs use fixed input/output GPU buffer addresses. The
three decoded slots remain separate; inputs are copied only when the endpoint
pair changes. GPU submission is bounded to eight output frames per drain.
Encoder backpressure alone did not prevent sustained performance degradation.
Model CPU submission timing is labeled accordingly; only whole-job elapsed
time is used for the realtime claim.

## Reproduction and evidence

- Export: `data/webgpu-export/bin/python scripts/export_rife_fast.py`.
- Independent references: `data/webgpu-export/bin/python scripts/prepare_rife_fast_parity.py`.
- Serve: `python3 scripts/serve_webgpu_tests.py --port 8771`.
- In `/tests.html`, run pixel and export checks separately for Fast and Quality.
- `/experiment.html` runs the actual application pipeline on the selected
  full source and records the finished file plus elapsed time in ignored
  `data/webgpu-tests/results/`. Test/experiment pages are excluded from Vercel.
- `verify_video_benchmark.py SOURCE OUTPUT STATS REPORT` independently checks
  all output video timestamps, complete decode, frame count/dimensions, unchanged
  audio payloads/timestamps, and the end-to-end time threshold.

## Failed candidates

Full-resolution mixed precision alone remained too slow. A lower-resolution
motion candidate with full-size ONNX warp tensors passed a five-second test
in 4.70 seconds but took **356.39 seconds** on the complete source. That run
failed the 1:1 target. Its evidence is `motion4-full.json`; it must not be
confused with the final bounded GPU implementation.

## Verified full-file result

The final bounded implementation processed the complete source in
**202.2384 seconds (3:22.24), 1.3177× realtime**, including model setup,
finalization and making the download ready. The source is 266.490703 seconds
(4:26.49). It generated 15,968 HEVC frames at 3840×1608 and 60000/1001 fps.
The independent verifier checked every video timestamp, decoded every frame,
and confirmed that all 11,475 AAC packet payloads and timestamps were unchanged.

Evidence: `data/webgpu-tests/results/fused-full{,-verification}.json` and
`fused-full.mp4`. The Fast graph SHA-256 is
`a50d4cd8b398f02d9bdf85d0369a5fc598dda110e4c92d8197c19f2f0b609b92`.
The output SHA-256 is
`9994a147481fbe60d5142aa91807ea5d50b69899c8bbb861d96870657a5017e3`.

Five independent PyTorch Fast-mode pixel checks passed: worst mean absolute
error 0.0337/255, maximum 7/255, and worst PSNR 62.83 dB. These compare the
browser to the **same Fast algorithm**, not to full-resolution Quality mode.
Quality's five original oracle checks also passed (maximum difference 1/255).
Both modes passed rational 24/25/29.97 scheduling, hard-cut holds, dimensions
requiring padding, single-frame input, repeated jobs, and invalid-file recovery.

## Remaining limits

 Performance on this source/device does not establish a one-hour,
other-browser, or other-GPU guarantee. The MP4 is still held in memory until
download; disk streaming is separate remaining work for long movies.

## Production deployment

The Fast/Quality build was deployed to https://video-4k60-webgpu.vercel.app/
as `dpl_9p45izZW3i1kiet7wd6vUpu3pCaA`. All eight app/model/license assets
matched the local bytes via SHA-256. Test, benchmark, experiment, and comparison
pages return 404 on production. Asset evidence is in
`data/webgpu-tests/results/fast-vercel-deployment.json`.

The deployed page was then tested through its actual file picker, Enhance,
and Download controls with the complete source. It finished in **240.0799
seconds (4:00.08), 1.1100× realtime**, including model download/setup and
making the file ready. No browser console errors were recorded. The downloaded
MP4 independently passed full decode, all 15,968 frame timestamps, expected
resolution/rate, and all 11,475 unchanged AAC payloads/timestamps.

Production evidence: `fast-production-full.json`,
`fast-production-verification.json`, and `fast-production-full.mp4` under
`data/webgpu-tests/results/`. `performance-validation.json` consolidates the
local and deployed results. The difference between 3:22 locally and 4:00 on
the live page illustrates why the measured margin is not a universal guarantee.

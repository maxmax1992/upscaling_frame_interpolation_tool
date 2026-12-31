# WebGPU browser prototype, 1080p to 4K60

**Superseded interpolation implementation:** the current browser entry point
uses RIFE 4.26 on WebGPU. See [RIFE implementation and validation](rife-webgpu-validation.md).
The measurements below describe the earlier classical block matcher and must
not be used as current RIFE throughput or quality claims.

Measured 2026-10-02 on the M3 Max, in Chromium 152 (the Claude desktop browser pane). Code is in `webgpu/`. Nothing leaves the browser: WebCodecs decodes, WGSL shaders interpolate and upscale, WebCodecs encodes HEVC in hardware, Mediabunny muxes the MP4 and copies the audio packets.

## Result

The browser pipeline is faster than the native tool and close in quality, but not equal. Real frames match once the bitrate is raised. In-between frames are about 4 VMAF behind.

BBB flying clip, 1080p30 to 2160p60, 600 frames, scored against the native 4K60 master:

| | native (VT FRC + MetalFX, 26 Mbit/s) | browser 25 Mbit/s | browser 40 Mbit/s | browser 80 Mbit/s |
|---|---|---|---|---|
| Output fps | 70 | 97 | 97 | 93 |
| VMAF, all frames | 91.64 | 86.65 | 89.20 | 90.76 |
| Real frames, VMAF / PSNR-Y | 97.99 / 42.50 | 92.35 / 42.05 | 96.08 / 43.01 | 98.49 / 43.48 |
| In-between frames, VMAF / PSNR-Y | 85.29 / 37.35 | 80.96 / 36.18 | 82.32 / 36.29 | 83.03 / 36.28 |

Tears of Steel clip, 1920x800 at 24 fps to 3840x1600 at 60 fps (the 2.5x case): browser 132 fps, native about 75 fps. Both detect the same nine scene cuts.

## Where the time goes

The browser run is limited by the hardware encoder, not the GPU. Throughput is the same 97 fps with interpolation switched off.

- Motion-compensated interpolation costs 1.5 ms per in-between frame.
- FSR1 upscale plus sharpening costs 0.65 ms per 4K frame.
- VideoToolbox frame-rate conversion costs about 24 ms per in-between frame (41.6 per second, from the earlier research).

So about 15 ms of GPU time per source frame is unused on this machine.

## What I learned

**Colour needs its own YUV conversion.** `importExternalTexture` brightens hardware-decoded frames on macOS by roughly gamma 0.9 and leaves software-decoded frames alone. The decoder ignores a `colorSpace` override. The encoder then writes canvas RGB back as BT.709 with no inverse, so the output came out 7.5 luma levels too bright. The page now copies the YUV planes out of each frame and converts them in a shader. Mean luma of a test frame is 91.87 against 91.83 in the source.

**Chrome's HEVC encoder has no B-frames.** Every frame is a P-frame, where the native AVAssetWriter encode uses a B-frame pyramid. At 25 Mbit/s the real frames score 92.4 VMAF against 98.0 native. They reach 96.1 at 40 Mbit/s and 98.5 at 80. This is a WebCodecs limit, not something the page can fix.

**Classical block matching stops about 1 dB short of Apple's model.** Even at 80 Mbit/s the in-between frames score 83.0 VMAF against 86.7 for the native tool at near-lossless quality. What moved the number:

- Matching on colour instead of luma added 0.6 dB. Light green leaves and white cloud have the same luma.
- Charging a flat price for samples outside the frame added 0.5 dB. Before that, content entering the picture matched against the clamped border.
- A median filter on the motion field added 0.1 dB.
- Finer motion levels, smaller patches, deeper pyramids and picking one frame instead of blending gained nothing or lost up to 1.2 dB.

The remaining errors are small objects that each move on their own (a field of fluttering leaves ghosts) and very fast, motion-blurred foreground.

## Not covered

- Only tested in Chromium on this Mac. Windows, Linux, other GPUs, Safari and Firefox are untested.
- The whole output file sits in RAM. A full movie needs a streaming target that writes to disk.
- 8-bit 4:2:0 SDR input only.
- Constant frame rate only.

## Next steps

1. Try RIFE through ONNX Runtime's WebGPU backend for the in-between frames. The spare 15 ms of GPU time per source frame is the budget.
2. Write to disk through the File System Access API so a two-hour movie fits.
3. Run the same clips on a Windows machine with an NVIDIA or AMD GPU.

## Reproduce

```bash
uv run app.py
```

- `http://localhost:8000/webgpu/enhance?src=/samples/bbb_flying_1080p30.mp4&save=1` runs the browser pipeline on the test clip and saves the result.
- `http://localhost:8000/webgpu` plays the 4K60 master, the Apple output and the browser output frame-locked, with zoom. "Score against left pane" computes VMAF, PSNR and SSIM for the other two.

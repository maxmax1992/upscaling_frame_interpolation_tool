# SOTA video/image super-resolution for 1080p → 4K (2x) on an M3 Max

Research date: 2026-09-30. Scope: live-action movies, fine-tuned on 5–20 of the user's own films, Core ML on an M3 Max (64 GB, 40-core GPU, 16-core ANE, macOS 26). Every number has a source in brackets. **(est)** marks my extrapolations and **(computed)** marks my own arithmetic from the architecture code. Source IDs are listed at the end.

## TL;DR

- **Run SR on the source frames, before frame interpolation.**
  - 216k frames at 1080p30 need 6.0–7.5 fps to fit 8–10 h. A 23.976 fps film has 173k frames and needs 4.8–6.0 fps.
  - Running SR after interpolation means 432k frames at 12–15 fps. Only UltraCompact (11 fps measured) and SuperUltraCompact (32 fps measured) get close.
  - The SR-first route has one condition: VideoToolbox frame-rate conversion at 4K has to fit the remaining time. VTFrameRateConversion accepts up to 8192×4320 [A4].
    - **Measured on this Mac:** 14.3 in-between frames/s at 4K, against 41.6 at 1080p (vtprobe, 2026-09-30).
    - That is about 4.2 h for a 30p movie's 216k in-betweens, **added to** the SR time unless the two overlap on separate engines.
    - SPAN-48 on the GPU alone would total about 14 h; `span_f32` or UltraCompact about 9–10 h.
- **Model: SPAN-S (48 ch) at 2x.** This is the architecture of 2x-LiveActionV1_SPAN.
  - About 0.41M inference parameters and 1.70 TFLOP per 1080p frame (computed). The 2.2M figure is the checkpoint, which includes the training-only branches [T1][T6].
  - GPU alone: 6.2 fps (measured), so 9.7 h for 216k frames.
  - GPU and ANE taking alternate frames: at most 10.4 fps (est), about 5.8 h. Apple does not document that GPU and ANE throughput add up, so this needs measuring.
  - Faster fallbacks:
    - traiNNer's `span_f32` (32 ch, 0.76 TFLOP): about 12 fps (est), about 5 h.
    - UltraCompact 64×8: 11 fps (measured), 5.5 h.
- **Try the zero-training baseline first.** macOS 26 `VTLowLatencyFrameInterpolationConfiguration(..., spatialScaleFactor: 2)` does a 2x upscale plus one interpolated frame per call [A1]. This Mac accepts a 1920×1080 config; fps and quality are unmeasured. Compare it with MetalFX on one clip before training anything.
- **Fine-tune in traiNNer-redux on MPS.**
  - Start from the LiveActionV1 or traiNNer `2x_*_SPAN_S` pretrain [T3][M1] and use pre-degraded paired data.
  - The trainer needs one device-line patch to run on MPS. `torch.compile` and AMP are not supported on MPS [T4].
  - Data sources, best first:
    - (a) your own Blu-ray/UHD pairs of the same film;
    - (c) teacher labels from an on-device heavy SISR model: RealPLKSR at about 0.5 fps (est), so 3k frames take about 1.7 h;
    - (b) synthetic 540p degradations.
  - Training takes 1–2 nights (est, 30–60k iterations). Measure it/s in the first 200 iterations.
- **No temporal or diffusion model fits the budget.**
  - BasicVSR++: about 60–120 h per movie (est). RealViformer: about 40–80 h.
  - Transformer VSR: days to weeks.
  - One-step diffusion (FlashVSR-Tiny, SeedVR2-3B): about 11 days to 10 months (est) [V1][V3][V5].
  - These are useful only as teachers, run on rented CUDA GPUs.
- **Expect modest metric gains.**
  - MetalFX already scores VMAF 99.0 on clean CG.
  - In the AIM 2024 efficient-VSR challenge, Lanczos had the best PSNR-Y of every entry; the learned models only improved VMAF [V2].
  - Judge candidates on held-out Blu-ray/UHD pairs with DISTS/LPIPS plus a flicker metric (tLPIPS), not on PSNR alone.

## Budget and speed model

| Route | Frames per 2 h movie | fps for 10 h | fps for 8 h |
|---|---|---|---|
| SR first, 1080p30 source | 216,000 | 6.0 | 7.5 |
| SR first, 23.976 fps source | 172,600 | 4.8 | 6.0 |
| SR after FRC, 4K60 | 432,000 | 12.0 | 15.0 |

- **Speed model (computed, fitted to your three Compact measurements):** t ≈ 15–20 ms + TFLOP / 16 TFLOP/s per frame.
  - Compact 64×16: 2.48 TFLOP, predicted 5.9 fps, measured 6.
  - UltraCompact: 1.26 TFLOP, predicted 10.7 fps, measured 11.
  - SuperUltraCompact: 0.19 TFLOP, predicted 37 fps, measured 32. At this size the fixed overhead dominates.
  - SPAN-S runs at about 0.75× its FLOP prediction (6.2 vs 8.3 fps) because its sigmoid gating and SiLU are elementwise ops.
  - "est" fps figures below use this model × 0.75 for SPAN-like nets.
- **Paper FLOP conventions.** Most SR papers report MACs under the name "FLOPs" (fvcore); NTIRE uses a 256² LR input at x4. I convert to x2 at a 1920×1080 input as 2 × MAC/px × 2,073,600. For example, SPAN's 9.83 G at 256² is 150k MAC/px [S3].
- **The ~15 ms fixed cost is Python `predict` I/O.** A native Swift pipeline with IOSurface buffers should cut it [A6]. Small models gain the most from that.

## Candidate table

Fine-tune support key: T = traiNNer-redux trainable, N = neosr trainable, S = loadable by spandrel [S2][T7][T9].

| Model | Year | Type | Params | TFLOP @1080p, x2 | Est. fps on M3 Max (how) | Quality evidence | License | Fine-tune support | Core ML / ANE notes | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| VT LowLatencyFrameInterpolation, 2x spatial | 2025 (macOS 26) | built-in SR + FI | – | – | unmeasured; 1080p config accepted | none published | OS API | no | runs inside VideoToolbox | **benchmark first** [A1] |
| MetalFX spatial (current) | – | non-learned | – | – | ~80 fps full pipeline (measured) | VMAF 99.0 / 42.6 dB on BBB (measured) | OS | no | GPU | baseline |
| Real-ESRGAN Compact 64×16 | 2021 | SISR | 0.60M | 2.48 (computed) | 6 (measured) → 10 h | Urban100 x2 31.72 dB (DF2K pretrain) [T6] | BSD-3 [S9] | T N S; 2x pretrain `2x_DF2K_Redux_Compact_450k` [T3] | conv + PReLU + PixelShuffle; ANE-friendly | backup |
| UltraCompact 64×8 | community | SISR | 0.30M | 1.26 (computed) | 11 (measured) → 5.5 h, or 10.9 h at 432k | public weights are anime only (your finding) | per weights | T S (no 2x pretrain listed) | same as Compact | speed fallback |
| SuperUltraCompact 24×8 | community | SISR | 0.045M | 0.19 (computed) | 32 (measured) → 3.8 h at 432k | no fidelity numbers | per weights | T S; `2x_BHI_small_Redux_SuperUltraCompact_500k` [T3] | same | only if SR must follow FRC |
| **SPAN-S 48 ch** (LiveActionV1) | 2024 | SISR | 0.41M inference [S1] | 1.70 (computed) | 6.2 GPU / 4.2 ANE (measured); ≤10.4 combined (est) | Urban100 x2 32.20 [S1]; won NTIRE 2024 ESR [S3] | code Apache-2.0 [S4]; official `2x-spanx2-ch48` weights Apache-2.0 [M3]; LiveActionV1 is CC-BY-NC-SA on OpenModelDB but Apache-2.0 in the author's repo [M1][M2] | T N S; 2x pretrains [T3] | 3×3 conv (reparameterized), SiLU, sigmoid gate, PixelShuffle; ran on ANE here | **recommended** |
| SPAN 32 ch (`span_f32`) | 2024 | SISR | ~0.18M (computed) | 0.76 (computed) | ~12 (est) → ~5 h | no published x2 numbers | Apache-2.0 | T S; no 2x pretrain listed | same as SPAN | speed fallback |
| NTIRE 2025–26 SPAN derivatives (SPANF, SPANV2, pruned + KD) | 2025–26 | SISR | 0.13–0.16M | ~0.55–0.62 (converted from x4) | ~15 (est) | x4 val 26.92 dB, same as SPAN [S5][S6] | varies | x4 challenge weights only | SPAN-like | reference for KD recipes |
| SPANPlus-STS | 2024 | SISR | 0.68M ckpt | n/a | ~1.5× SPAN-S (est from 4090 ratio 169 vs 111 fps [T6]; ratios across backends are unreliable) | no pretrained weights [S7] | Apache-2.0 | T N; not S | STS/ST use PixelShuffle; base/S use DySample (grid_sample) | optional |
| RealPLKSR 64×28, k17 | 2024 | SISR | 7.4M | 30.5 (computed) | ~0.5 (est) | Urban100 x2 33.44 (LN, DF2K) [T6] | MIT [S8] | T N S; `2x_DF2K_Redux_RealPLKSRLayerNorm_450k` [T3] | dense 17×17 conv on a 16-ch slice; GroupNorm/LN; non-LN variant `supports_half=False` [T9] | **teacher** |
| PLKSR-tiny | 2024 | SISR | 2.35M | 9.7 (converted) | ~1.4 (est) | Urban100 32.58; iPhone 12 Core ML 181 ms at 640×360 [S8] | MIT | T N S | conv-only; repo has a Core ML path | too slow |
| SAFMN | 2023 | SISR | 0.23M | 0.94 (converted) | 1–5 (est; FLOPs mislead) | Urban100 31.84 [S10]; iPhone Core ML 224 ms, slower than PLKSR-tiny despite 10× fewer MACs [S8] | Apache-2.0 | T N S | LayerNorm, depthwise, adaptive max-pool | no |
| DITN-Real | 2023 | SISR (transformer) | 0.43M | 1.56 (converted) | <1 (est) | Urban100 31.96 [S11]; iPhone Core ML 1460 ms [S8] | Apache-2.0 | T N S | attention, softmax | no |
| Omni-SR | 2023 | SISR (transformer) | 0.77M | 3.5 (converted) | <2 (est) | Urban100 33.05 [S12] | Apache-2.0 | T N S | window + channel attention, LN | no |
| ESC | 2025 | SISR (hybrid) | 0.95M | 10.7 (converted) | <1 (est) | Urban100 33.46 [S13] | MIT | N; T (`escrealm`); not S | FlashAttention windows, 13×13 kernel, LN | no (quality reference) |
| TSPANv2 (5-frame SPAN) | 2025 | light VSR | ≈ SPAN-S × blocks | ~6.8 at 48 ch (computed: 4 SPAN-body passes per frame); ~3.4 with window caching | ~2–4 (est) | no paper or benchmarks [T5][T10] | see repo | T (`clip_size: 5`) | conv + PixelShuffle, no flow; pads to a multiple of 64 | try at 24–32 ch if flicker is bad |
| AIM 2024 efficient VSR (FSMD, SuperBicubic++) | 2024 | light VSR, x4 | 0.4–1.6M | ~1.7 (converted from 207 GMAC, 540p→4K) | ~6–8 (est) | VMAF 55.9–64.1 vs Lanczos 46.1; Lanczos best PSNR-Y 34.65 [V2] | code availability unknown | – | conv + reparameterization + PixelShuffle | evidence only |
| BasicVSR++ / RealBasicVSR | 2022 | VSR | 7.3M / 6.3M | ~14 (converted ×36 from 0.39 T at 180p) | 0.5–1 (est) → 60–120 h | REDS4 32.39 [V4] | Apache-2.0 | BasicSR/mmagic (CUDA) | deformable conv has no Core ML op; flow warp | no |
| RealViformer | 2024 | VSR | 5.3M | n/a | 0.7–1.4 s/frame (est) → 40–80 h | no-reference metrics only [V6] | MIT | own repo | SpyNet, grid_sample, attention | no |
| RVRT / MIA-VSR / IART | 2022–24 | VSR transformers | 10.8 / 16.5 / 13.4M | 2.2 / 1.6 / 1.6 T at 180p x4 | 2–11 s/frame (est) → 6–28 days | REDS4 32.75 / 32.78 / 32.90 [V4][V7][V8] | CC-BY-NC / Apache / MIT | CUDA | deformable and window attention | no |
| FlashVSR-Tiny | 2025–26 | one-step diffusion VSR | 1.75B | n/a | 4.5–9 s per 4K frame (est) → 11–23 days | MUSIQ 52.3, DOVER 7.48 [V1] | Apache-2.0 | no | Wan2.1 DiT with a CUDA block-sparse attention kernel | rented-GPU teacher |
| SeedVR2-3B | 2025–26 | one-step diffusion VSR | 3.4B | n/a | 61–123 s per 4K frame (est); 61 GB at 720p on A800 [V5] | MUSIQ 51.1, DOVER 8.18 [V3] | Apache-2.0 | no | DiT + causal VAE; VAE is >95% of runtime | rented-GPU teacher |
| SeedVR-7B, STAR, Upscale-A-Video, VEnhancer, DLoRAL, DOVE | 2024–25 | multi-step or very large diffusion | 1–10B | n/a | minutes to hours per 4K frame (est) | [V9]–[V14] | mixed; Upscale-A-Video is non-commercial | no | 3D attention, 15–50 steps | infeasible |

How the diffusion and VSR estimates were made: take the reported A100/A800 seconds per frame, scale linearly to 8.29 Mpx of output, then multiply by 10–20× for the M3 Max (est). CUDA-only kernels would make MPS slower still. All of these models report x4 results; their x2 behaviour is unverified.

## Fine-tuning plan

### Data preparation

Common to all options:
- Hold one whole movie out for evaluation.
- From each training movie, take 1 frame every 3–5 s. Skip credits, black frames and near-duplicates. That gives 1.5–2.5k frames per movie, or 10–40k for 5–20 films (est).
- Store random crops, e.g. 4 × 512² HR crops per frame, rather than full 4K PNGs.
- For comparison, LiveActionV1 used 36k images (a 6k-image set × 6 degradations) and 490k iterations [M2].

**(a) Paired Blu-ray 1080p and UHD 4K masters (best).**
- LR is the real Blu-ray frame and HR is the aligned UHD frame, so there is no scale gap.
- Tone-map the UHD from PQ/BT.2020 to BT.709. ffmpeg's `zscale=transfer=linear,tonemap=hable,zscale=transfer=bt709` or libplacebo `bt.2390` both work. libplacebo applies embedded film grain and Dolby Vision RPU by default [D4].
- The Blu-ray is a separate SDR grade, so tone mapping won't match its colours. Colour-match each shot, or make colour errors cheap in the loss: traiNNer has `colorloss` and `hsluvloss` [T8]; LiveActionV1 used a consistency loss to stop colour shifts [M2].
- Align temporally (frame offsets) and spatially (crop, scale, framing) with ImgAlign (affine + flow, warps HR onto LR, MIT) or vs_align (VapourSynth, spatial + temporal). Both are CPU/CUDA only, so run them on CPU [D2][D3].
- Drop pairs that still correlate poorly after alignment.
- Check each title first. Where the UHD was upscaled from a 2K intermediate, or has different DNR or grain, the pairs teach little or the wrong thing. I found no primary data on how common this is.

**(b) Self-supervised pairs.**
- HR is the 1080p Blu-ray frame. LR is a 0.5× downscale with a random kernel (bicubic, Lanczos or area), mild blur and noise, then an H.264/HEVC pass.
- Video Destroyer can generate the codec degradations (ffmpeg, random codecs; GPL-3.0) [D1].
- Real-ESRGAN's full second-order ranges are much heavier than a Blu-ray source warrants [S9]: blur σ up to 3, noise σ up to 30, JPEG 30–95. Use milder ranges (est). Heavy degradation training erases film grain.
- Risk: the model learns 540→1080 statistics and then gets applied at 1080→2160.

**(c) Teacher → student distillation.**
- LR is the real 1080p frame and HR is a teacher's 4K output, so there is no scale gap. The student can only match the teacher, never beat it.
- On-device teacher: RealPLKSR 2x at about 0.5 fps (est), so 3k frames take about 1.7 h and 20k take about 11 h.
- Diffusion teachers (FlashVSR-Tiny, SeedVR2-3B):
  - Only on a rented CUDA GPU. An A100 does about 0.45 s per 4K frame for FlashVSR-Tiny (est) [V1].
  - They invent texture, so check their outputs by eye.
  - They are trained for x4, so they need a 540p input or a downscale of the 8K output.
- NTIRE 2025–26 winners used SPAN plus knowledge distillation (ConvLoRA, pruning + KD) [S5][S6], so the SPAN student route is well tested.

### Framework

- **traiNNer-redux** [T1]:
  - Last push 2026-09-10. It has SPAN, SPAN_S, Compact, RealPLKSR and TSPAN templates plus 2x pretrains.
  - Patches needed for MPS:
    - Device: `base_model.py` picks `cuda` or `cpu`; change it to `mps` [T4].
    - Degradation: use the paired dataset. The on-the-fly Real-ESRGAN degradation model calls `.cuda()` [T4].
    - Compile: set `use_compile: false`, because it requires Triton [T4].
    - AMP: set `use_amp: false` at first. The docs say "NVIDIA only", but autocast follows the device type, so test fp16 or bf16 autocast afterwards [T2][T4].
  - Use PyTorch ≥2.13 if you add a flow-warp temporal loss; grid_sample backward only landed on MPS in 2.13 [P2].
- **neosr** [N1]: hard-codes `cuda`, needs CUDA ≥12.4 and has been inactive since 2025-06.
- **BasicSR** [N2]: last release 2022, CUDA or CPU only.
- **MPS itself** can train these nets: autocast since PyTorch 2.5, bf16 on macOS 14+, and a fp16 GradScaler [P1][P3]. MPSInductor (`torch.compile`) is still an early prototype [P4].
- **Export:** use spandrel to load the checkpoint, call `eval()` (which fuses Conv3XC into a single 3×3 conv), trace, then convert with coremltools [T9][S4].

### Config sketch (traiNNer-redux; keys from the SPAN_S templates [T2])

```yaml
name: 2x_SPAN_S_movies_ft
scale: 2
use_amp: false            # "NVIDIA only" in docs; try fp16/bf16 autocast on MPS later
use_compile: false        # needs Triton (CUDA)
num_gpu: 1                # after patching base_model.py to select "mps"
datasets:
  train:
    type: pairedimagedataset
    dataroot_gt: [datasets/movies/hr]   # (a) aligned UHD crops | (b) 1080p crops | (c) teacher 4K crops
    dataroot_lq: [datasets/movies/lr]   # (a) Blu-ray crops     | (b) degraded 540p | (c) real 1080p crops
    lq_size: 96
    use_hflip: true
    use_rot: false
    batch_size_per_gpu: 16
  val: {type: pairedimagedataset, dataroot_gt: [datasets/val/hr], dataroot_lq: [datasets/val/lr]}
network_g: {type: span_s, norm: false}   # check `norm` against the pretrain
path:
  pretrain_network_g: pretrained/2x_LiveActionV1_SPAN.pth   # or 2x_BHI_small_Redux_SPAN_S_1m30k
  strict_load_g: true
train:
  ema_decay: 0.999
  optim_g: {type: AdamW, lr: !!float 1e-4, betas: [0.9, 0.99]}   # 1e-4 is the documented fine-tune LR [T11]
  total_iter: 40000
  losses:
    - {type: msssiml1loss, loss_weight: 1.0}
    - {type: perceptualloss, loss_weight: 0.05}
    - {type: hsluvloss, loss_weight: 0.5}   # colour robustness for option (a)
    # optional stage 2: ganloss 0.003–0.01 (LiveActionV1 used 0.003 [M2]); a higher GAN weight flickers more
val: {val_enabled: true, val_freq: 2000}   # metrics: calculate_psnr / calculate_lpips / calculate_dists
```

### Training-time estimate (est; measure it/s first)

- SPAN-S training graph: about 1.8M MAC per LR pixel with the unfused Conv3XC blocks (computed). Compact: 0.6M.
- One iteration (batch 16, 96² LR) is about 0.27 TMAC forward, or about 1.6 TFLOP with the backward pass.
- Assume PyTorch MPS reaches 3–7 TFLOP/s, i.e. 20–50% of what Core ML achieves; I found no primary MPS training benchmark [P1]. Then:
  - Generator only: 1.5–4 it/s.
  - With perceptual loss and a GAN discriminator: 0.5–1.5 it/s.
- 40k iterations therefore take 3–7 h fidelity-only, or 7–22 h with perceptual + GAN: 1–2 nights.
- Reference point: LiveActionV1 ran at about 1.25 it/s on one unnamed CUDA GPU (batch 20, 64² LR) [M2].
- Compact trains about 3× cheaper per iteration (computed).

### Evaluation

- **Test set:** from the held-out movie, 200–500 aligned Blu-ray/UHD pairs, plus 3–5 clips of 5–10 s: a static shot, a slow pan, a dark grainy scene and fine text or foliage.
- **Full-reference metrics** against the UHD: PSNR-Y, VMAF (4K model), LPIPS and DISTS. traiNNer has `calculate_lpips`, `calculate_dists` and `calculate_topiq` [T2].
- **Flicker:** tLPIPS and tOF from TecoGAN [Q2], plus the flow-based warping error from Lai et al. [Q1].
  - VMAF's motion feature is only a frame difference, not a flicker metric [Q4].
- **No UHD copy?** Use DOVER (no-reference) plus visual A/B comparison [Q3].
- **Baselines:** Lanczos, MetalFX and the VT LowLatencyFrameInterpolation 2x path.
- **Suggested acceptance rule:** beat MetalFX on DISTS/LPIPS with tLPIPS no worse than MetalFX, and VMAF no more than 0.5 below it.

## Deployment on Apple Silicon

- **Pipeline:**
  - Native Swift, an ML Program in fp16, and a fixed 1920×1080 input. Fixed shapes beat enumerated shapes, which beat flexible ones; flexible shapes run on ANE only with `reshapeFrequency=.infrequent` [A7].
  - IOSurface-backed CVPixelBuffers and preallocated `outputBackings`, so frames move between compute units without copies [A6].
- **Op placement:**
  - Apple publishes no per-op ANE list. Check placement per model with `MLComputePlan` or the Xcode Core ML performance report [A8].
  - Layout: the last axis must be 64-byte aligned. W = 1920 in fp16 is 3840 B, which is aligned [A9].
  - Plain conv, PReLU, sigmoid and PixelShuffle fit ANE; your SPAN measurement confirms this.
  - Likely to slow down or fall off ANE: attention, LayerNorm/GroupNorm, large-kernel or depthwise conv, pooling, and grid_sample/DySample. Evidence: iPhone Core ML timings in the PLKSR paper [S8] and a community list [A10]. There is no Apple statement on 17×17 kernels.
- **fp16:**
  - Plain conv/PReLU nets are fp16-safe; Real-ESRGAN runs fp16 by default [S9].
  - Norms and softmax risk overflow. `compute_precision=FLOAT32` bars the ANE [A2].
  - The coremltools RMSNorm conversion has an open eps bug [A3].
  - RealPLKSR without LayerNorm is marked not half-safe [T9].
- **GPU + ANE split:**
  - Run two MLModel instances (`.cpuAndGPU` and `.cpuAndNeuralEngine`) on alternating frames with async prediction.
  - Apple says async gains "heavily depend" on the compute units and hardware, and doesn't claim the throughputs add [A5].
  - Bandwidth is not the limit (est): Compact at 6 fps moves about 57 GB/s of the 400 GB/s available [A11].
  - The ceiling is the sum of the two, 6.2 + 4.2 = 10.4 fps for SPAN-S. That is +68%, not 2×, because the ANE is slower.
  - VT frame-rate conversion and MetalFX share the GPU; the HEVC encoder is separate.
- **Tiling:**
  - Whole-frame on the GPU is fine; the 16384 limit is Metal's texture limit, not an ANE limit [A7].
  - There is no documented ANE maximum size. If the ANE rejects a 1080p frame, use 2×2 tiles of 960×540 with a 16–24 px halo, which costs about 7–9% extra (est).
- **Other Apple scalers:**
  - `VTSuperResolutionScaler` offers 4x only on this Mac.
  - `VTLowLatencySuperResolutionScaler` allows 2x only for inputs up to 960×540. A 2×2 tiling would fit it, but it was built for video conferencing and seams are a risk [A1].

## Temporal stability (cheapest first)

1. **Order.** With SR first, interpolation blends two SR frames, so SR never processes synthetic frames. Never mix learned SR on source frames with MetalFX on interpolated ones: the alternating sharpness produces 30 Hz pulsing.
2. **Losses.** Use fidelity-heavy losses (MS-SSIM+L1) with a GAN weight of 0.01 or less. Spatial GANs produce temporally incoherent detail, which is what TecoGAN addresses [Q2].
3. **Temporal loss during fine-tuning.** Add the short-term warping loss from Lai et al. using precomputed optical flow; flow is needed only during training [Q1]. It needs clip data (traiNNer `PairedVideoDataset`, `clip_size`) [T5] and grid_sample backward on MPS (PyTorch ≥2.13) [P2].
4. **Light multi-frame model.** TSPANv2 uses no flow and is Core ML-friendly, but it runs 2–4× the SPAN-S cost at 48 ch (computed from the arch). At 24–32 ch it would fit the budget (est) [T10].
5. **Post-hoc deflickering** (All-in-One Deflicker) optimizes an atlas per video, which is impractical at feature-film length [Q5].

## Risks and unknowns

- **4K frame-rate conversion cost** is unmeasured, and the SR-first route depends on it.
- **GPU + ANE additivity:** power, thermals and scheduling.
- **The VT LowLatencyFrameInterpolation 2x path** has unknown quality and speed on film.
- **LiveActionV1 licence:** CC-BY-NC-SA on OpenModelDB but Apache-2.0 in the author's repo [M1][M2]. The licences of the traiNNer pretrains weren't checked.
- **MPS training:**
  - Every framework needs patches; no trainer supports MPS officially [T4][N1][N2].
  - The alignment tools are CPU/CUDA only.
  - Training throughput is an estimate with no primary benchmark.
- **Data:**
  - UHD discs sourced from 2K intermediates.
  - HDR vs SDR grading mismatches.
  - Film grain, which models either smooth away or amplify.
  - The scale gap in option (b).
- **Metrics may not reward learned SR.** PSNR favours Lanczos-like output [V2], and the MetalFX 99.0 VMAF is on clean CG, so real Blu-ray/UHD numbers will differ.
- **FLOP extrapolation** holds only for plain conv nets. Anything with norm, attention or depthwise layers must be measured.

## Sources

- **Measured / Apple:**
  - A1 VT: https://developer.apple.com/documentation/videotoolbox/vtlowlatencyframeinterpolationconfiguration · https://developer.apple.com/documentation/videotoolbox/vtlowlatencysuperresolutionscalerconfiguration · https://developer.apple.com/documentation/videotoolbox/vtsuperresolutionscalerconfiguration · https://developer.apple.com/videos/play/wwdc2025/300/
  - A2 https://apple.github.io/coremltools/docs-guides/source/typed-execution.html
  - A3 https://github.com/apple/coremltools/issues/2821
  - A4 https://developer.apple.com/documentation/videotoolbox/vtframerateconversionconfiguration
  - A5 https://developer.apple.com/videos/play/wwdc2023/10049/
  - A6 https://developer.apple.com/videos/play/wwdc2022/10027/ · https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings
  - A7 https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html · https://github.com/apple/coremltools/issues/2545 · https://github.com/apple/coremltools/issues/283
  - A8 https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n · https://developer.apple.com/videos/play/wwdc2024/10161/
  - A9 https://machinelearning.apple.com/research/neural-engine-transformers
  - A10 https://github.com/hollance/neural-engine/blob/master/docs/unsupported-layers.md
  - A11 https://support.apple.com/en-us/117737
- **SISR:**
  - S1 SPAN https://arxiv.org/abs/2311.12770
  - S2 https://github.com/the-database/traiNNer-redux/blob/master/docs/source/arch_reference.md
  - S3 NTIRE24 ESR https://arxiv.org/abs/2404.10343
  - S4 https://github.com/hongyuanyu/SPAN
  - S5 NTIRE25 ESR https://arxiv.org/abs/2504.10686
  - S6 NTIRE26 ESR https://arxiv.org/abs/2604.03198
  - S7 https://github.com/umzi2/SPANPlus
  - S8 PLKSR https://arxiv.org/abs/2404.11848 · https://github.com/dslisleedh/PLKSR
  - S9 Real-ESRGAN https://arxiv.org/abs/2107.10833 · https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py · https://github.com/xinntao/Real-ESRGAN/blob/master/options/train_realesrgan_x4plus.yml
  - S10 SAFMN https://arxiv.org/abs/2302.13800 · https://github.com/sunny2109/SAFMN
  - S11 DITN https://arxiv.org/abs/2308.02794 · https://github.com/yongliuy/DITN
  - S12 Omni-SR https://arxiv.org/abs/2304.10244 · https://github.com/Francis0625/Omni-SR
  - S13 ESC https://arxiv.org/abs/2503.06671 · https://github.com/dslisleedh/ESC
- **Models on OpenModelDB:**
  - M1 https://openmodeldb.info/models/2x-LiveActionV1-SPAN
  - M2 https://github.com/jcj83429/upscaling/tree/9332e7d5b07747ff347e5abdc43f8144364de9f7/2xLiveActionV1_SPAN
  - M3 https://openmodeldb.info/models/2x-spanx2-ch48
- **Training:**
  - T1 https://github.com/the-database/traiNNer-redux
  - T2 https://github.com/the-database/traiNNer-redux/tree/master/options/_templates/train/SPAN · https://github.com/the-database/traiNNer-redux/blob/master/docs/source/config_reference.md
  - T3 https://github.com/the-database/traiNNer-redux/releases/tag/pretrained-models
  - T4 https://github.com/the-database/traiNNer-redux/blob/master/traiNNer/models/base_model.py · https://github.com/the-database/traiNNer-redux/blob/master/traiNNer/models/realesrgan_model.py
  - T5 https://github.com/the-database/traiNNer-redux/blob/master/traiNNer/data/paired_video_dataset.py
  - T6 https://github.com/the-database/traiNNer-redux/blob/master/docs/source/resources/benchmark2x.csv · https://github.com/the-database/traiNNer-redux/blob/master/traiNNer/archs/span_arch.py
  - T7 https://github.com/neosr-project/neosr/tree/master/neosr/archs
  - T8 https://github.com/the-database/traiNNer-redux/blob/master/docs/source/loss_reference.md
  - T9 https://github.com/chaiNNer-org/spandrel · https://github.com/chaiNNer-org/spandrel/blob/main/libs/spandrel/spandrel/architectures/PLKSR/__init__.py
  - T10 https://github.com/the-database/traiNNer-redux/blob/master/traiNNer/archs/temporal_span_v2_arch.py · https://github.com/Kim2091/TSPANv2
  - T11 https://github.com/the-database/traiNNer-redux/blob/master/docs/source/training_guidelines.md
  - N1 https://github.com/neosr-project/neosr
  - N2 https://github.com/XPixelGroup/BasicSR/releases/tag/v1.4.2
  - P1 https://docs.pytorch.org/docs/2.14/notes/mps.html
  - P2 https://github.com/pytorch/pytorch/releases/tag/v2.13.0
  - P3 https://github.com/pytorch/pytorch/releases/tag/v2.5.0 · https://github.com/pytorch/pytorch/pull/150255
  - P4 https://github.com/pytorch/pytorch/issues/150121
- **VSR and diffusion:**
  - V1 FlashVSR https://arxiv.org/abs/2510.12747 · https://github.com/OpenImagingLab/FlashVSR
  - V2 AIM24 efficient VSR https://arxiv.org/abs/2409.17256
  - V3 SeedVR2 https://arxiv.org/abs/2506.05301 · https://github.com/ByteDance-Seed/SeedVR
  - V4 RVRT (with BasicVSR++ tables) https://arxiv.org/abs/2206.02146 · https://github.com/ckkelvinchan/BasicVSR_PlusPlus · RealBasicVSR https://arxiv.org/abs/2111.12704
  - V5 InfVSR (A800 runtime/memory table) https://arxiv.org/abs/2510.00948
  - V6 RealViformer https://arxiv.org/abs/2407.13987
  - V7 MIA-VSR https://arxiv.org/abs/2401.06312
  - V8 IART https://arxiv.org/abs/2305.00163
  - V9 SeedVR https://arxiv.org/abs/2501.01320
  - V10 STAR https://arxiv.org/abs/2501.02976
  - V11 Upscale-A-Video https://arxiv.org/abs/2312.06640
  - V12 VEnhancer https://arxiv.org/abs/2407.07667
  - V13 DLoRAL https://arxiv.org/abs/2506.15591
  - V14 DOVE https://arxiv.org/abs/2505.16239
- **Data, temporal consistency and metrics:**
  - D1 https://github.com/Kim2091/video-destroyer
  - D2 https://github.com/sonic41592/ImgAlign
  - D3 https://github.com/pifroggi/vs_align
  - D4 https://ffmpeg.org/ffmpeg-filters.html
  - Q1 Lai et al. https://arxiv.org/abs/1808.00449
  - Q2 TecoGAN https://arxiv.org/abs/1811.09393
  - Q3 DOVER https://github.com/VQAssessment/DOVER
  - Q4 https://github.com/Netflix/vmaf/blob/master/resource/doc/features.md
  - Q5 https://arxiv.org/abs/2303.08120

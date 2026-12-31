import { Input, ALL_FORMATS, BlobSource, VideoSampleSink, EncodedPacketSink, Output, Mp4OutputFormat, BufferTarget,
         VideoSampleSource, EncodedAudioPacketSource, VideoSample, canEncodeVideo }
  from 'https://cdn.jsdelivr.net/npm/mediabunny@1.61.0/dist/bundles/mediabunny.min.mjs';

import { createRife } from './rife.js';

const RATES = [[24000, 1001], [24, 1], [25, 1], [30000, 1001], [30, 1], [50, 1], [60000, 1001], [60, 1]];

// A scene cut is a one-frame spike in mafd (mean abs luma difference to the previous frame, 0..100) above both
// neighbours: the same rule as cuts_from_mafd in enhance.py, so it needs the frame after the cut too.
const cutAt = (m, i) => m[i] - Math.max(m[i - 1], m[i + 1] ?? -Infinity) >= 1.5;
{ // self-check, same vector as test_enhance.py: dark-scene spike, cut out of a moving shot, bright cut
  const m = [0, .1, .1, 4, .1, 3.8, 3.9, 8.5, .1, 9, 10, 9.5, 2, 25, 9, 9];
  console.assert(String(m.map((_, i) => i).filter(i => i && cutAt(m, i))) === '3,7,13', 'cut detector');
}

// ---------------------------------------------------------------- shaders
const VS = /* wgsl */`
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return VO(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}`;

// Decoded YUV planes -> rgba8, subsequently packed as planar RGB for RIFE. The planes are converted
// here rather than through importExternalTexture: browsers colour-manage imported video differently per decoder (macOS
// hardware frames come out ~gamma 0.9 brighter, software frames untouched), while the encoder writes canvas RGB back
// with no inverse. Doing the matrix ourselves keeps coded values intact on every platform.
const INGEST = VS + /* wgsl */`
struct C { kr: f32, kb: f32, yoff: f32, yscale: f32, cscale: f32, nv12: f32, cshift: vec2f }
@group(0) @binding(0) var ty: texture_2d<f32>;
@group(0) @binding(1) var tu: texture_2d<f32>;
@group(0) @binding(2) var tv: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var<uniform> c: C;
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let y = (textureSampleLevel(ty, smp, i.uv, 0.0).r - c.yoff) * c.yscale;
  let cuv = i.uv + c.cshift;  // chroma is sited on the left luma column, not between columns
  let cb = (textureSampleLevel(tu, smp, cuv, 0.0).r - 128.0 / 255.0) * c.cscale;
  let vv = textureSampleLevel(tv, smp, cuv, 0.0);
  let cr = (mix(vv.r, vv.g, c.nv12) - 128.0 / 255.0) * c.cscale;
  let r = y + 2.0 * (1.0 - c.kr) * cr;
  let b = y + 2.0 * (1.0 - c.kb) * cb;
  let g = (y - c.kr * r - c.kb * b) / (1.0 - c.kr - c.kb);
  return vec4f(saturate(vec3f(r, g, b)), saturate(y));
}`;

const EASU = VS + /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
fn tap(p: vec2i) -> vec3f { return textureLoad(src, clamp(p, vec2i(0), vec2i(textureDimensions(src)) - 1), 0).rgb; }
fn luma(c: vec3f) -> f32 { return c.b * 0.5 + (c.r * 0.5 + c.g); }
struct DL { dir: vec2f, len: f32 }
fn edge(acc: DL, w: f32, lA: f32, lB: f32, lC: f32, lD: f32, lE: f32) -> DL {
  var r = acc;
  let dirX = lD - lB;
  let lenX = saturate(abs(dirX) / max(max(abs(lD - lC), abs(lC - lB)), 1e-6));
  let dirY = lE - lA;
  let lenY = saturate(abs(dirY) / max(max(abs(lE - lC), abs(lC - lA)), 1e-6));
  r.dir += vec2f(dirX, dirY) * w;
  r.len += (lenX * lenX + lenY * lenY) * w;
  return r;
}
fn weight(off: vec2f, dir: vec2f, len: vec2f, lob: f32, clp: f32) -> f32 {
  let v = vec2f(off.x * dir.x + off.y * dir.y, -off.x * dir.y + off.y * dir.x) * len;
  let d2 = min(dot(v, v), clp);
  var wB = 0.4 * d2 - 1.0;
  var wA = lob * d2 - 1.0;
  wB *= wB; wA *= wA;
  return (1.5625 * wB - 0.5625) * wA;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let pp0 = i.uv * vec2f(textureDimensions(src)) - 0.5;
  let fp = floor(pp0);
  let pp = pp0 - fp;
  let ip = vec2i(fp);
  //    b c
  //  e f g h
  //  i j k l
  //    n o
  let b = tap(ip + vec2i(0, -1)); let c = tap(ip + vec2i(1, -1));
  let e = tap(ip + vec2i(-1, 0)); let f = tap(ip); let g = tap(ip + vec2i(1, 0)); let h = tap(ip + vec2i(2, 0));
  let ii = tap(ip + vec2i(-1, 1)); let j = tap(ip + vec2i(0, 1)); let k = tap(ip + vec2i(1, 1)); let l = tap(ip + vec2i(2, 1));
  let n = tap(ip + vec2i(0, 2)); let o = tap(ip + vec2i(1, 2));
  let bL = luma(b); let cL = luma(c); let eL = luma(e); let fL = luma(f); let gL = luma(g); let hL = luma(h);
  let iL = luma(ii); let jL = luma(j); let kL = luma(k); let lL = luma(l); let nL = luma(n); let oL = luma(o);
  var a = DL(vec2f(0.0), 0.0);
  a = edge(a, (1.0 - pp.x) * (1.0 - pp.y), bL, eL, fL, gL, jL);
  a = edge(a, pp.x * (1.0 - pp.y), cL, fL, gL, hL, kL);
  a = edge(a, (1.0 - pp.x) * pp.y, fL, iL, jL, kL, nL);
  a = edge(a, pp.x * pp.y, gL, jL, kL, lL, oL);
  var dir = a.dir;
  let dirR = dot(dir, dir);
  if (dirR < 1.0 / 32768.0) { dir = vec2f(1.0, 0.0); } else { dir = dir * inverseSqrt(dirR); }
  var len = a.len * 0.5;
  len *= len;
  let stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
  let len2 = vec2f(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  let lob = 0.5 + (0.25 - 0.04 - 0.5) * len;
  let clp = 1.0 / lob;
  var col = vec3f(0.0); var ws = 0.0; var w = 0.0;
  w = weight(vec2f(0, -1) - pp, dir, len2, lob, clp); col += b * w; ws += w;
  w = weight(vec2f(1, -1) - pp, dir, len2, lob, clp); col += c * w; ws += w;
  w = weight(vec2f(-1, 1) - pp, dir, len2, lob, clp); col += ii * w; ws += w;
  w = weight(vec2f(0, 1) - pp, dir, len2, lob, clp); col += j * w; ws += w;
  w = weight(vec2f(0, 0) - pp, dir, len2, lob, clp); col += f * w; ws += w;
  w = weight(vec2f(-1, 0) - pp, dir, len2, lob, clp); col += e * w; ws += w;
  w = weight(vec2f(1, 1) - pp, dir, len2, lob, clp); col += k * w; ws += w;
  w = weight(vec2f(2, 1) - pp, dir, len2, lob, clp); col += l * w; ws += w;
  w = weight(vec2f(2, 0) - pp, dir, len2, lob, clp); col += h * w; ws += w;
  w = weight(vec2f(1, 0) - pp, dir, len2, lob, clp); col += g * w; ws += w;
  w = weight(vec2f(1, 2) - pp, dir, len2, lob, clp); col += o * w; ws += w;
  w = weight(vec2f(0, 2) - pp, dir, len2, lob, clp); col += n * w; ws += w;
  return vec4f(min(max(max(f, g), max(j, k)), max(min(min(f, g), min(j, k)), col / ws)), 1.0);
}`;

// FSR 1.0 RCAS at its default 0.2 stops: contrast-adaptive sharpening that cannot ring past the local min/max.
const RCAS = VS + /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
fn at(p: vec2i) -> vec3f { return textureLoad(src, clamp(p, vec2i(0), vec2i(textureDimensions(src)) - 1), 0).rgb; }
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let p = vec2i(i.pos.xy);
  let b = at(p + vec2i(0, -1)); let d = at(p + vec2i(-1, 0)); let e = at(p); let f = at(p + vec2i(1, 0)); let h = at(p + vec2i(0, 1));
  let mn = min(min(b, d), min(f, h));
  let mx = max(max(b, d), max(f, h));
  let hitMin = min(mn, e) / (4.0 * mx + 1e-6);
  let hitMax = (1.0 - max(mx, e)) / (4.0 * mn - 4.0 - 1e-6);
  let l = max(-hitMin, hitMax);
  let lobe = max(-0.1875, min(max(l.r, max(l.g, l.b)), 0.0)) * exp2(-0.2);
  return vec4f((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 1.0);
}`;

export async function enhance(blob, { fps = 60, height = 2160, mbps = 25, mode = 'fast', onProgress = () => {} } = {}) {
  const log = onProgress, started = performance.now();
  let resultStats;
  if (!Number.isInteger(fps) || !Number.isInteger(height) || ![fps, height, mbps].every(Number.isFinite) || fps < 24 || fps > 120 || height < 480 || height > 4320 || mbps < 2 || mbps > 200) throw new Error("Invalid output settings");
  let device;
  let gpuError = null, rife = null, ctx = null, output = null, finalized = false;
  const resources = [];
  const track = resource => { resources.push(resource); return resource; };
  const onGpuError = e => { gpuError ??= e.error.message; };

  const input = new Input({ source: new BlobSource(blob), formats: ALL_FORMATS });
  try {
  const vt = await input.getPrimaryVideoTrack(), at = await input.getPrimaryAudioTrack();
  if (!vt) throw new Error('no video track');
  const w = vt.displayWidth, h = vt.displayHeight;
  // ponytail: constant frame rate assumed, snapped to the nearest standard rate; VFR sources need per-frame timestamps
  const rate = (await vt.computePacketStats(120)).averagePacketRate;
  const [srcNum, srcDen] = RATES.reduce((a, b) => Math.abs(b[0] / b[1] - rate) < Math.abs(a[0] / a[1] - rate) ? b : a);
  const [dstNum, dstDen] = srcDen === 1001 ? [fps * 1000, 1001] : [fps, 1];
  const num = srcNum * dstDen, den = srcDen * dstNum;  // output frame g sits at source position g*num/den
  const s = Math.min(height * 16 / 9 / w, height / h);
  const W = Math.round(w * s / 2) * 2, H = Math.round(h * s / 2) * 2;

  // ---- output: hardware HEVC (H.264 where HEVC encode is missing), audio packets copied untouched
  const bitrate = Math.round(mbps * 1e6 * (W * H * dstNum / dstDen) / (3840 * 2160 * 60));  // mbps is quoted at 4K60
  const enc = { bitrate, hardwareAcceleration: 'prefer-hardware', keyFrameInterval: 2, latencyMode: 'quality' };
  const codec = await canEncodeVideo('hevc', { width: W, height: H, ...enc }) ? 'hevc' : 'avc';
  // ponytail: whole file held in RAM (BufferTarget); a full movie needs StreamTarget -> showSaveFilePicker()
  output = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target: new BufferTarget() });
  const vsrc = new VideoSampleSource({ codec, ...enc });
  output.addVideoTrack(vsrc, { frameRate: dstNum / dstDen });
  let asrc = null, apackets = null, apending = null, aconfig = null;
  // ponytail: audio is copied only when MP4 can hold its codec, otherwise dropped; re-encode to AAC when that bites
  const audio = !at ? 'no audio' : output.format.getSupportedCodecs().includes(at.codec) ? `${at.codec} audio copied` : `audio dropped (${at.codec} does not fit MP4)`;
  if (audio.endsWith('copied')) {
    asrc = new EncodedAudioPacketSource(at.codec);
    output.addAudioTrack(asrc);
    apackets = new EncodedPacketSink(at).packets();
    aconfig = await at.getDecoderConfig();
  }
  await output.start();
  const pumpAudio = async upTo => {  // keep audio interleaved with video so the muxer never buffers much
    while (apackets) {
      apending ??= (await apackets.next()).value;
      if (!apending) { apackets = null; break; }
      if (apending.timestamp > upTo) break;
      await asrc.add(apending, aconfig ? { decoderConfig: aconfig } : undefined);
      aconfig = null; apending = null;
    }
  };

  // ---- GPU resources
  log('Preparing RIFE 4.26…');
  rife = await createRife(w, h, { onProgress: log, mode });
  device = rife.device;
  device.addEventListener("uncapturederror", onGpuError);
  const canvas = new OffscreenCanvas(W, H);
  ctx = canvas.getContext('webgpu');
  const cfmt = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: cfmt, alphaMode: 'opaque' });
  const smp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
  const pipe = (code, format) => {
    const m = device.createShaderModule({ code });
    return device.createRenderPipeline({ layout: 'auto', vertex: { module: m }, fragment: { module: m, targets: [{ format }] } });
  };
  const P = { ingest: pipe(INGEST, 'rgba8unorm'), easu: pipe(EASU, 'rgba8unorm'), rcas: pipe(RCAS, cfmt) };
  const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  const ubuf = data => {
    const b = track(device.createBuffer({ size: data.length * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    device.queue.writeBuffer(b, 0, new Float32Array(data));
    return b;
  };
  // Two endpoints plus one frame of lookahead for scene-cut detection.
  const frames = [0, 1, 2].map(() => track(device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: RT })));
  const mid = track(device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: RT | GPUTextureUsage.STORAGE_BINDING }));
  const up = track(device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: RT }));

  const draw = (ce, pipeline, view, entries) => {
    const pass = ce.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((resource, binding) => ({ binding, resource })) }));
    pass.draw(3);
    pass.end();
  };
  const level = (tex, l) => tex.createView({ baseMipLevel: l, mipLevelCount: 1 });

  let planes = null, pixels = null, cbuf = null, thumb = null;
  const ingest = async (sample, tex, slot) => {  // -> mafd against the previous frame
    if (!planes) {
      // ponytail: 8-bit 4:2:0 SDR only (what H.264/HEVC movies are); 10-bit/HDR needs r16 planes and tone mapping
      if (sample.format !== 'NV12' && sample.format !== 'I420') throw new Error(`unsupported pixel format ${sample.format}`);
      const nv12 = sample.format === 'NV12', cw = (w + 1) >> 1, ch = (h + 1) >> 1;
      const plane = (format, pw, ph) => track(device.createTexture({ size: [pw, ph], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }));
      planes = [plane('r8unorm', w, h), plane(nv12 ? 'rg8unorm' : 'r8unorm', cw, ch)];
      planes.push(nv12 ? planes[1] : plane('r8unorm', cw, ch));
      pixels = new Uint8Array(sample.allocationSize());
      const cs = sample.colorSpace, sd = cs.matrix === 'smpte170m' || cs.matrix === 'bt470bg' || (!cs.matrix && h < 720);
      const [kr, kb] = sd ? [0.299, 0.114] : [0.2126, 0.0722];
      cbuf = ubuf(cs.fullRange ? [kr, kb, 0, 1, 1, +nv12, 0.5 / w, 0] : [kr, kb, 16 / 255, 255 / 219, 255 / 224, +nv12, 0.5 / w, 0]);
    }
    const layout = await sample.copyTo(pixels);
    layout.forEach((l, k) => device.queue.writeTexture({ texture: planes[k] }, pixels, { offset: l.offset, bytesPerRow: l.stride },
                                                       [planes[k].width, planes[k].height]));
    const ce = device.createCommandEncoder();
    draw(ce, P.ingest, level(tex, 0), [...planes.map(t => t.createView()), smp, { buffer: cbuf }]);
    rife.ingest(ce, tex, slot);
    device.queue.submit([ce.finish()]);
    // ponytail: every 8th luma sample, not low-passed like the native tool's 480p proxy; average blocks if cuts misfire
    const { offset, stride } = layout[0], cur = new Uint8Array(Math.ceil(w / 8) * Math.ceil(h / 8));
    let k = 0, sad = 0;
    for (let y = 0; y < h; y += 8) for (let x = 0; x < w; x += 8, k++) {
      cur[k] = pixels[offset + y * stride + x];
      if (thumb) sad += Math.abs(cur[k] - thumb[k]);
    }
    thumb = cur;
    return sad * 100 / k / 256;
  };
  // ---- main loop
  const t0 = performance.now(), mafd = [];
  let g = 0, n = 0;
  const emit = async (ce, tex) => {
    draw(ce, P.easu, up.createView(), [level(tex, 0)]);
    draw(ce, P.rcas, ctx.getCurrentTexture().createView(), [up.createView()]);
    device.queue.submit([ce.finish()]);
    const vf = new VideoFrame(canvas, { timestamp: Math.round(g * dstDen / dstNum * 1e6), duration: Math.round(dstDen / dstNum * 1e6) });
    const vs = new VideoSample(vf);
    try { await vsrc.add(vs); } finally { vs.close(); vf.close(); }  // encoder backpressure
    g++;
    // Encoder queue size does not bound pending WebGPU work. Drain every
    // eight outputs so snapshots and command buffers cannot accumulate for
    // the duration of a movie, degrading sustained throughput.
    if (g % 8 === 0) await device.queue.onSubmittedWorkDone();
  };
  const interval = async (i, hasNext) => {  // every output frame g with i <= g*num/den < i+1
    const end = Math.ceil((i + 1) * den / num), cur = frames[i % 3], nxt = frames[(i + 1) % 3];
    const cut = hasNext && cutAt(mafd, i + 1);
    while (g < end) {
      const rem = g * num - i * den, ce = device.createCommandEncoder();
      if (rem === 0 || !hasNext) await emit(ce, cur);        // real frame, or hold the last one
      else if (cut) await emit(ce, rem * 2 < den ? cur : nxt);  // never blend across a cut: nearest real frame
      else { await rife.interpolate(i % 3, (i + 1) % 3, rem / den, mid); await emit(ce, mid); }
    }
    await pumpAudio((i + 1) * srcDen / srcNum);
    if (i % 24 === 0) log(`${g} frames  ${(g / (performance.now() - t0) * 1000).toFixed(1)} fps  (${w}x${h}@${(srcNum / srcDen).toFixed(2)} → ${W}x${H}@${(dstNum / dstDen).toFixed(2)}, ${codec})`);
  };
  for await (const sample of new VideoSampleSink(vt).samples()) {
    if (gpuError) throw new Error(gpuError);
    try { mafd.push(await ingest(sample, frames[n % 3], n % 3)); } finally { sample.close(); }
    if (n >= 2) await interval(n - 2, true);
    n++;
  }
  if (!n) throw new Error("The video has no decodable frames");
  if (n >= 2) await interval(n - 2, true);
  await interval(n - 1, false);
  await pumpAudio(Infinity);
  await output.finalize();
  finalized = true;
  await device.queue.onSubmittedWorkDone();
  if (gpuError) throw new Error(gpuError);
  const secs = (performance.now() - t0) / 1000, gcd = (a, b) => b ? gcd(b, a % b) : a, k = gcd(den, num);
  return { buffer: output.target.buffer, stats: resultStats = { engine: `RIFE 4.26 ${mode} · WebGPU`, mode, rife: rife.stats, totalSecs: (performance.now() - started) / 1000, frames: g, srcFrames: n, secs, fps: g / secs, realtime: n * srcDen / srcNum / secs, w, h, W, H,
           src: srcNum / srcDen, dst: dstNum / dstDen, ratio: `${den / k}/${num / k}`, mbps, codec, audio, cuts: mafd.map((_, i) => i).filter(i => i && cutAt(mafd, i)) } };
  } finally {
    if (output && !finalized) await output.cancel().catch(() => {});
    if (rife) await rife.dispose();
    ctx?.unconfigure();
    resources.forEach(resource => resource.destroy());
    input.dispose();
    device?.removeEventListener('uncapturederror', onGpuError);
    if (resultStats) {
      resultStats.totalSecs = (performance.now() - started) / 1000;
      resultStats.sourceDurationSecs = resultStats.srcFrames / resultStats.src;
      resultStats.totalRealtime = resultStats.sourceDurationSecs / resultStats.totalSecs;
    }
  }
}

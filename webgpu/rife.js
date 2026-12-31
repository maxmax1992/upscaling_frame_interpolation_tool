import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.webgpu.min.mjs';

// ORT owns a single backend per page. Reuse its device across jobs; release each
// session and each of our buffers, but do not destroy the shared device.
ort.env.wasm.numThreads = 1;
const models = new Map();
export async function createRife(width, height, { onProgress = () => {}, mode = 'fast' } = {}) {
  if (!navigator.gpu) throw new Error('WebGPU is not available. Use a desktop browser with WebGPU enabled.');
  if (!['fast', 'quality'].includes(mode)) throw new Error('Unknown interpolation mode');
  const fast = mode === 'fast', multiple = 64, scale = fast ? 4 : 1, channels = fast ? 5 : 3, layout = fast ? 'NHWC' : 'NCHW';
  const modelFile = fast ? 'rife-v4.26-fast' : 'rife-v4.26';
  let { bytes: modelBytes, sha256: modelSha256 } = models.get(modelFile) || {};
  ort.env.webgpu.powerPreference = 'high-performance';
  const started = performance.now(), W = Math.ceil(width / scale / multiple) * multiple, H = Math.ceil(height / scale / multiple) * multiple;
  const stats = { model: 'RIFE 4.26', runtime: 'onnxruntime-web 1.30.0', provider: 'webgpu',
    cpuFallbackDisabled: true, mode, layout, precision: fast ? 'mixed float16/float32' : 'float32', motionScale: fast ? .25 : 1, paddedWidth: W, paddedHeight: H,
    inferences: 0, inferenceSubmitMs: 0, firstSubmissionMs: 0, timing: 'CPU submission only; overall processing time includes GPU completion' };
  onProgress('Loading RIFE 4.26 model…');
  if (!modelBytes) {
    const manifest = await fetch(new URL(`./models/${modelFile}.json`, import.meta.url)).then(r => {
      if (!r.ok) throw new Error('RIFE model manifest is missing');
      return r.json();
    });
    const response = await fetch(new URL(`./models/${modelFile}.onnx`, import.meta.url));
    if (!response.ok) throw new Error(`RIFE model download failed (${response.status})`);
    const bytes = await response.arrayBuffer();
    const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join('');
    if (digest !== manifest.sha256) throw new Error('RIFE model checksum mismatch. Reload to fetch the complete model.');
    modelBytes = bytes; modelSha256 = digest;
    models.set(modelFile, { bytes, sha256: digest });
  }
  onProgress('Preparing RIFE on WebGPU…');
  const session = await ort.InferenceSession.create(modelBytes, {
    // Quality retains the independently verified NCHW graph. Fast pads its
    // 15-channel first convolution to 16 to avoid ORT's NHWC texture bug.
    executionProviders: [{ name: 'webgpu', preferredLayout: layout }], graphOptimizationLevel: 'all',
    enableGraphCapture: true,
    freeDimensionOverrides: { height: H, width: W }, preferredOutputLocation: 'gpu-buffer',
    // Fail visibly if an inference operator cannot run on WebGPU.
    extra: { session: { disable_cpu_ep_fallback: '1' } }
  });
  // ORT 1.30's native WebGPU EP creates its own device. Obtain that device
  // AFTER session creation so ingest, inference, and rendering share it.
  const device = await ort.env.webgpu.device;
  if (!device) { await session.release(); throw new Error('RIFE did not initialize a WebGPU device'); }
  stats.modelSha256 = modelSha256;
  const buffers = [];
  try {
  const buffer = size => {
    const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    buffers.push(b); return b;
  };
  const images = [0, 1, 2].map(() => buffer(W * H * 3 * 4)), result = buffer(W * H * channels * 4), time = buffer(16);
  const tensor = (b, dims) => ort.Tensor.fromGpuBuffer(b, { dataType: 'float32', dims });
  // Graph capture requires stable feed addresses. Rotating decoded slots are
  // copied on the GPU; no input/output readback occurs during inference.
  const stable = [buffer(W * H * 3 * 4), buffer(W * H * 3 * 4)];
  const inputs = stable.map(b => tensor(b, [1, 3, H, W])), output = tensor(result, [1, channels, H, W]), timestep = tensor(time, [1, 1, 1, 1]);
  const pipeline = code => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const pack = pipeline(fast ? `
    @group(0) @binding(0) var src: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
    fn read(p: vec2u) -> vec3f {
      if (p.x >= ${width}u || p.y >= ${height}u) { return vec3f(0.0); }
      return textureLoad(src, vec2i(p), 0).rgb;
    }
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= ${W}u || id.y >= ${H}u) { return; }
      // align_corners=false bilinear downsample by exactly four, with zero
      // padding. Sampling centers are x*4+1.5, y*4+1.5.
      let q = id.xy * 4u + 1u;
      let rgb = (read(q) + read(q + vec2u(1, 0)) + read(q + vec2u(0, 1)) + read(q + vec2u(1, 1))) * 0.25;
      let p = id.y * ${W}u + id.x;
      dst[p] = rgb.r; dst[p + ${W * H}u] = rgb.g; dst[p + ${W * H * 2}u] = rgb.b;
    }` : `
    @group(0) @binding(0) var src: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= ${W}u || id.y >= ${H}u) { return; }
      var rgb = vec3f(0.0);
      if (id.x < ${width}u && id.y < ${height}u) { rgb = textureLoad(src, vec2i(id.xy), 0).rgb; }
      let p = id.y * ${W}u + id.x;
      dst[p] = rgb.r; dst[p + ${W * H}u] = rgb.g; dst[p + ${W * H * 2}u] = rgb.b;
    }`);
  const unpack = pipeline(fast ? `
    @group(0) @binding(0) var<storage, read> src: array<f32>;
    @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
    @group(0) @binding(2) var image0: texture_2d<f32>;
    @group(0) @binding(3) var image1: texture_2d<f32>;
    fn field(c: u32, p: vec2u, f: vec2f) -> f32 {
      let q = min(p + vec2u(1), vec2u(${W - 1}, ${H - 1}));
      let base = c * ${W * H}u;
      return mix(mix(src[base + p.y * ${W}u + p.x], src[base + p.y * ${W}u + q.x], f.x),
                 mix(src[base + q.y * ${W}u + p.x], src[base + q.y * ${W}u + q.x], f.x), f.y);
    }
    fn sampleImage(tex: texture_2d<f32>, point: vec2f) -> vec3f {
      let p = clamp(point, vec2f(0.0), vec2f(${width - 1}.0, ${height - 1}.0));
      let a = vec2i(floor(p)); let b = min(a + vec2i(1), vec2i(${width - 1}, ${height - 1}));
      let f = fract(p);
      return mix(mix(textureLoad(tex, a, 0).rgb, textureLoad(tex, vec2i(b.x, a.y), 0).rgb, f.x),
                 mix(textureLoad(tex, vec2i(a.x, b.y), 0).rgb, textureLoad(tex, b, 0).rgb, f.x), f.y);
    }
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= ${width}u || id.y >= ${height}u) { return; }
      let pixel = vec2f(id.xy);
      let coord = clamp((pixel + 0.5) * 0.25 - 0.5, vec2f(0.0), vec2f(${W - 1}.0, ${H - 1}.0));
      let p = vec2u(floor(coord)); let f = fract(coord);
      let flow0 = vec2f(field(0u, p, f), field(1u, p, f)) * 4.0;
      let flow1 = vec2f(field(2u, p, f), field(3u, p, f)) * 4.0;
      let mask = 1.0 / (1.0 + exp(-field(4u, p, f)));
      let rgb = sampleImage(image0, pixel + flow0) * mask + sampleImage(image1, pixel + flow1) * (1.0 - mask);
      textureStore(dst, vec2i(id.xy), vec4f(rgb, 1.0));
    }` : `
    @group(0) @binding(0) var<storage, read> src: array<f32>;
    @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= ${width}u || id.y >= ${height}u) { return; }
      let p = id.y * ${W}u + id.x;
      textureStore(dst, vec2i(id.xy), vec4f(src[p], src[p + ${W * H}u], src[p + ${W * H * 2}u], 1.0));
    }`);
  function dispatch(ce, p, resources, w, h) {
    const pass = ce.beginComputePass(); pass.setPipeline(p);
    pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })) }));
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); pass.end();
  }
  const textures = [];
  const generations = [0, 0, 0];
  let previousPair = "";
  stats.loadMs = performance.now() - started;
  return {
    stats, device,
    ingest(ce, texture, slot) { textures[slot] = texture; generations[slot]++; dispatch(ce, pack, [texture.createView(), { buffer: images[slot] }], W, H); },
    async interpolate(a, b, t, target) {
      const start = performance.now();
      const pair = `${a}:${generations[a]}:${b}:${generations[b]}`;
      if (pair !== previousPair) {
        const copy = device.createCommandEncoder();
        copy.copyBufferToBuffer(images[a], 0, stable[0], 0, W * H * 3 * 4);
        copy.copyBufferToBuffer(images[b], 0, stable[1], 0, W * H * 3 * 4);
        device.queue.submit([copy.finish()]);
        previousPair = pair;
      }
      device.queue.writeBuffer(time, 0, new Float32Array([t]));
      const results = await session.run({ img0: inputs[0], img1: inputs[1], timestep }, { output });
      if (results.output.location !== 'gpu-buffer') throw new Error('RIFE output unexpectedly left WebGPU');
      stats.tensorLocation = results.output.location;
      // Preserve GPU queue order without blocking CPU submission for every frame.
      // The caller drains the GPU every eight output frames to bound work.
      const elapsed = performance.now() - start;
      if (!stats.inferences) stats.firstSubmissionMs = elapsed;
      stats.inferences++; stats.inferenceSubmitMs += elapsed;
      const ce = device.createCommandEncoder();
      dispatch(ce, unpack, [{ buffer: result }, target.createView(), ...(fast ? [textures[a].createView(), textures[b].createView()] : [])], width, height);
      device.queue.submit([ce.finish()]);
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone();
      await session.release();
      buffers.forEach(b => b.destroy());
    }
  };
  } catch (error) {
    await session.release();
    buffers.forEach(b => b.destroy());
    throw error;
  }
}

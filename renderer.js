// renderer.js — WebGPU 3DGS 光柵化器（與 decoder 共用 device，高斯資料留在 GPU）。
// 流程/幀：對每個 layer：depthKey(compute) → scan(compute) → scatter(compute, GPU counting sort) → splat render pass。
// 跨 clip crossfade 用「影像空間混合」：兩層各自完整渲染到離屏紋理，再 mix(texA,texB,t) 輸出——
// 亮度嚴格線性（per-gaussian 透明度淡化會因 alpha 合成的乘法性讓背景透出、造成亮暗脈動，故不採用）。
// 高斯記錄 = 17 floats（ply-ready）：[0..2]xyz [6..8]f_dc [9]opacity_logit [10..12]scale_log [13..16]quat(w,x,y,z)
const BINS = 65536;

// Uniforms shared by every shader. rng / qc / qlo / qsz are only used by the baked format.
const CAM = `struct Cam { view:mat4x4<f32>, proj:mat4x4<f32>, campos:vec4<f32>, vp:vec4<f32>, nf:vec4<f32>, cnt:vec4<u32>,
  rng:vec4<u32>, qc:vec4<f32>, qlo:vec4<f32>, qsz:vec4<f32> };
@group(0) @binding(0) var<uniform> cam: Cam;`;

// Record accessors, one set per frame format: gPos / gScale / gQuat (w,x,y,z) / gCol (rgb, opacity)
const ACC_F = (gf) => `${gf}
fn gPos(g:u32)->vec3<f32> { return vec3<f32>(gf(g,0u), gf(g,1u), gf(g,2u)); }
fn gScale(g:u32)->vec3<f32> { return exp(vec3<f32>(gf(g,10u), gf(g,11u), gf(g,12u))); }
fn gQuat(g:u32)->vec4<f32> { return normalize(vec4<f32>(gf(g,13u), gf(g,14u), gf(g,15u), gf(g,16u))); }
fn gCol(g:u32)->vec4<f32> { return vec4<f32>(vec3<f32>(gf(g,6u), gf(g,7u), gf(g,8u)) * 0.28209479177387814 + 0.5, 1.0/(1.0+exp(-gf(g,9u)))); }`;
const ACC = {
  // f32: 17 floats per Gaussian; f16: 9 u32 per Gaussian
  f32: ACC_F(`@group(0) @binding(1) var<storage, read> gauss: array<f32>;
fn gf(g:u32,k:u32)->f32 { return gauss[g*17u+k]; }`),
  f16: ACC_F(`@group(0) @binding(1) var<storage, read> gauss: array<u32>;
fn gf(g:u32,k:u32)->f32 { let u=gauss[g*9u+(k>>1u)]; let p=unpack2x16float(u); return select(p.x, p.y, (k&1u)==1u); }`),
  // baked16 (scripts/bake_web_demo.py): [x16 y16] [z16 sx8 sy8] [sz8 quat 2+7+7+7] [r8 g8 b8 a8]
  // rng = (global count, clip-static offset, clip-static count, frame offset)
  baked: `@group(0) @binding(1) var<storage, read> gauss: array<vec4<u32>>;
fn gIdx(g:u32)->u32 {
  if (g < cam.rng.x) { return g; }
  let k = g - cam.rng.x;
  if (k < cam.rng.z) { return cam.rng.y + k; }
  return cam.rng.w + (k - cam.rng.z);
}
fn gPos(g:u32)->vec3<f32> { let w=gauss[gIdx(g)];
  let u=vec3<f32>(vec3<u32>(w.x&0xffffu, w.x>>16u, w.y&0xffffu))/65535.0;
  return sinh(cam.qlo.xyz + u*cam.qsz.xyz)*cam.qc.w + cam.qc.xyz; }
fn gScale(g:u32)->vec3<f32> { let w=gauss[gIdx(g)];
  return exp(vec3<f32>(vec3<u32>((w.y>>16u)&0xffu, w.y>>24u, w.z&0xffu))/255.0*cam.qsz.w + cam.qlo.w); }
fn gQuat(g:u32)->vec4<f32> { let q=gauss[gIdx(g)].z>>8u;
  let r=(vec3<f32>(vec3<u32>((q>>2u)&127u, (q>>9u)&127u, (q>>16u)&127u))/127.0*2.0-1.0)*0.70710678;
  let m=sqrt(max(0.0, 1.0-dot(r,r)));
  switch (q&3u) { case 0u: { return vec4<f32>(m,r.x,r.y,r.z); } case 1u: { return vec4<f32>(r.x,m,r.y,r.z); }
    case 2u: { return vec4<f32>(r.x,r.y,m,r.z); } default: { return vec4<f32>(r.x,r.y,r.z,m); } } }
fn gCol(g:u32)->vec4<f32> { return unpack4x8unorm(gauss[gIdx(g)].w); }`,
};
const fmtOf = (l) => l.fmt || (l.f16 ? 'f16' : 'f32');

const depthWGSL = (fmt) => `
${CAM}
${ACC[fmt]}
@group(0) @binding(2) var<storage, read_write> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= cam.cnt.x) { return; }
  let t = cam.view * vec4<f32>(gPos(i), 1.0);   // camera space, looking down -z
  let depth = -t.z;
  // Skip what cannot touch the screen: outside near/far, or further off-screen than its largest possible splat.
  if (depth < cam.nf.x || depth > cam.nf.y) { keys[i] = 0xffffffffu; return; }
  let s = gScale(i); let f = vec2<f32>(cam.proj[0][0], cam.proj[1][1]);
  let k = t.xy / depth;                          // splat σ in pixels ≤ σ_world · focal · |J| + dilation
  let sigma = max(s.x, max(s.y, s.z)) / depth * sqrt(1.0 + dot(k, k)) * max(f.x*cam.vp.x, f.y*cam.vp.y) * 0.5 + 0.55;
  let ext = min(2.8285 * sigma, 2048.0) * 2.0 * 1.4143 / cam.vp.xy;
  if (any(abs(k * f) > vec2<f32>(1.0) + ext)) { keys[i] = 0xffffffffu; return; }
  let tk = clamp((depth - cam.nf.x) / (cam.nf.y - cam.nf.x), 0.0, 1.0);
  let key = 65535u - u32(tk * 65535.0);   // 遠的 key 小 → 升序 = 遠到近
  keys[i] = key;
  atomicAdd(&hist[key], 1u);
}`;

// Exclusive prefix sum of the histogram in three parallel passes over 256 blocks of 256 bins:
// block-local sums → sums of the blocks → add each block's start. Also writes the drawIndirect arguments.
const WGSL_SCAN = `
@group(0) @binding(0) var<storage, read> hist: array<u32>;
@group(0) @binding(1) var<storage, read_write> offs: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<u32>;
@group(0) @binding(3) var<storage, read_write> blocks: array<u32>;
@compute @workgroup_size(1)
fn local(@builtin(workgroup_id) w: vec3<u32>) {
  var acc = 0u; let b = w.x * 256u;
  for (var k=0u; k<256u; k=k+1u) { offs[b+k] = acc; acc = acc + hist[b+k]; }
  blocks[w.x] = acc;
}
@compute @workgroup_size(1)
fn total() {
  var acc = 0u;
  for (var k=0u; k<256u; k=k+1u) { let n = blocks[k]; blocks[k] = acc; acc = acc + n; }
  args[0] = 4u; args[1] = acc; args[2] = 0u; args[3] = 0u;
}
@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) g: vec3<u32>) { offs[g.x] = offs[g.x] + blocks[g.x >> 8u]; }`;

const WGSL_SCATTER = `
${CAM}
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> offs: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sortedIdx: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= cam.cnt.x) { return; }
  if (keys[i] == 0xffffffffu) { return; }        // culled
  let pos = atomicAdd(&offs[keys[i]], 1u);
  sortedIdx[pos] = i;
}`;

const renderWGSL = (fmt) => `
${CAM}
${ACC[fmt]}
@group(0) @binding(2) var<storage, read> sortedIdx: array<u32>;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32>, @location(1) xy: vec2<f32> };

fn quatMat(q: vec4<f32>) -> mat3x3<f32> {
  let w=q.x; let x=q.y; let y=q.z; let z=q.w;   // ply rot = (w,x,y,z)；標準 R（column-major）
  return mat3x3<f32>(
    1.0-2.0*(y*y+z*z), 2.0*(x*y+w*z),     2.0*(x*z-w*y),
    2.0*(x*y-w*z),     1.0-2.0*(x*x+z*z), 2.0*(y*z+w*x),
    2.0*(x*z+w*y),     2.0*(y*z-w*x),     1.0-2.0*(x*x+y*y));
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let gi = sortedIdx[ii];
  let center = gPos(gi);
  let scale = gScale(gi);
  let q = gQuat(gi);
  let rgba = gCol(gi);

  // 標準 EWA：Σ_world = R·diag(s²)·Rᵀ → Σ_cam = Rv·Σ·Rvᵀ → Σ_2d = J·Σ_cam·Jᵀ
  let R = quatMat(q);
  let Sd = mat3x3<f32>(scale.x*scale.x,0.0,0.0, 0.0,scale.y*scale.y,0.0, 0.0,0.0,scale.z*scale.z);
  let Sigma = R * Sd * transpose(R);
  let t = cam.view * vec4<f32>(center, 1.0);                                  // 相機空間
  let Rv = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);    // world→cam 旋轉
  let Scam = Rv * Sigma * transpose(Rv);
  let focal = vec2<f32>(cam.proj[0][0]*cam.vp.x*0.5, cam.proj[1][1]*cam.vp.y*0.5);
  // J（2x3，row2=0）column-major：col0=(fx/z,0,0) col1=(0,fy/z,0) col2=(-fx·x/z²,-fy·y/z²,0)
  let J = mat3x3<f32>(focal.x/t.z, 0.0, 0.0,
                      0.0, focal.y/t.z, 0.0,
                      -(focal.x*t.x)/(t.z*t.z), -(focal.y*t.y)/(t.z*t.z), 0.0);
  let cov = J * Scam * transpose(J);
  var c0 = cov[0][0] + 0.3; let c1 = cov[0][1]; var c2 = cov[1][1] + 0.3;

  let mid = 0.5*(c0+c2);
  let det = c0*c2 - c1*c1;
  let rad = sqrt(max(0.0, mid*mid - det));   // 合法協方差 rad≤mid → lam2≥0，不會 NaN
  let lam1 = mid + rad;
  let lam2 = max(mid - rad, 0.0);
  let dir = normalize(vec2<f32>(c1, lam1 - c0) + vec2<f32>(1e-6, 0.0));
  let majorAxis = min(sqrt(2.0*lam1), 1024.0) * dir;
  let minorAxis = min(sqrt(2.0*lam2), 1024.0) * vec2<f32>(dir.y, -dir.x);

  // quad 角（triangle-strip 4 點）
  var corner = vec2<f32>(-2.0,-2.0);
  if (vi==1u) { corner = vec2<f32>(2.0,-2.0); }
  else if (vi==2u) { corner = vec2<f32>(-2.0,2.0); }
  else if (vi==3u) { corner = vec2<f32>(2.0,2.0); }

  let clip = cam.proj * t;
  if (clip.w <= 0.0) { var o: VOut; o.pos = vec4<f32>(0.0,0.0,2.0,1.0); o.col=vec4<f32>(0.0); o.xy=vec2<f32>(0.0); return o; }
  let offset = (corner.x*majorAxis + corner.y*minorAxis) / cam.vp.xy * 2.0;
  var o: VOut;
  o.pos = vec4<f32>(clip.xy/clip.w + offset, clip.z/clip.w, 1.0);
  o.col = rgba;
  o.xy = corner;
  return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let A = -dot(in.xy, in.xy);
  if (A < -4.0) { discard; }
  let a = exp(A) * in.col.a;
  return vec4<f32>(in.col.rgb * a, a);   // premultiplied
}`;

// 影像空間 crossfade 合成：out = mix(texA, texB, t)（premultiplied 影像線性混合合法）
const COMP_WGSL = `
struct P { t: vec4<f32> };
@group(0) @binding(0) var texA: texture_2d<f32>;
@group(0) @binding(1) var texB: texture_2d<f32>;
@group(0) @binding(2) var<uniform> pr: P;
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
  return vec4<f32>(p[vi], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let c = vec2<i32>(pos.xy);
  return mix(textureLoad(texA, c, 0), textureLoad(texB, c, 0), pr.t.x);
}`;

export function createRenderer(device, canvas, maxCount) {
  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'premultiplied' });

  const ST = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST;
  const keys = device.createBuffer({ size: maxCount * 4, usage: ST });
  const sortedIdx = device.createBuffer({ size: maxCount * 4, usage: ST });
  const hist = device.createBuffer({ size: BINS * 4, usage: ST | CD | GPUBufferUsage.COPY_SRC });
  const offs = device.createBuffer({ size: BINS * 4, usage: ST | CD });
  const drawArgs = device.createBuffer({ size: 16, usage: ST | GPUBufferUsage.INDIRECT });
  const CAMSZ = 256; // view(64)+proj(64)+campos+vp+nf+cnt+rng+qc+qlo+qsz(8×16)
  const cam = device.createBuffer({ size: CAMSZ, usage: GPUBufferUsage.UNIFORM | CD });

  const mkPipe = (code, ep) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: ep || 'main' } });
  const pScatter = mkPipe(WGSL_SCATTER);
  const scanModule = device.createShaderModule({ code: WGSL_SCAN });
  const scanLayout = device.createBindGroupLayout({ entries: ['read-only-storage', 'storage', 'storage', 'storage']
    .map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
  const scanPasses = [['local', 256], ['total', 1], ['add', BINS / 256]].map(([entryPoint, groups]) => ({ groups,
    pipe: device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [scanLayout] }), compute: { module: scanModule, entryPoint } }) }));
  const blocks = device.createBuffer({ size: 256 * 4, usage: ST });
  // one depth + render pipeline per frame format, compiled on first use
  const pDepthF = {}, pRenderF = {};
  const mkRender = (fmt) => { const m = device.createShaderModule({ code: renderWGSL(fmt) }); return device.createRenderPipeline({ layout: 'auto',
    vertex: { module: m, entryPoint: 'vs' },
    fragment: { module: m, entryPoint: 'fs', targets: [{ format, blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } }] },
    primitive: { topology: 'triangle-strip' } }); };
  function ensurePipes(fmt) { if (!pDepthF[fmt]) { pDepthF[fmt] = mkPipe(depthWGSL(fmt)); pRenderF[fmt] = mkRender(fmt); } }

  const bgScan = device.createBindGroup({ layout: scanLayout, entries: [
    {binding:0,resource:{buffer:hist}},{binding:1,resource:{buffer:offs}},{binding:2,resource:{buffer:drawArgs}},{binding:3,resource:{buffer:blocks}}]});

  // 每個 layer slot 一個 cam uniform（count/fade 不同）+ 對應的 scatter bind group（lazy 建立）
  const camBufs = [cam], scatterBGs = [];
  function slotCam(i) {
    if (!camBufs[i]) camBufs[i] = device.createBuffer({ size: CAMSZ, usage: GPUBufferUsage.UNIFORM | CD });
    if (!scatterBGs[i]) scatterBGs[i] = device.createBindGroup({ layout: pScatter.getBindGroupLayout(0), entries: [
      {binding:0,resource:{buffer:camBufs[i]}},{binding:1,resource:{buffer:keys}},{binding:2,resource:{buffer:offs}},{binding:3,resource:{buffer:sortedIdx}}]});
    return camBufs[i];
  }
  slotCam(0);
  // (frame buffer, slot, format) → {d: depth BG, r: render BG}；frame buffer 都是預解碼常駐的，用 WeakMap 快取
  const bgCache = new WeakMap();
  function bgsFor(buffer, fmt, slot) {
    let m = bgCache.get(buffer); if (!m) { m = new Map(); bgCache.set(buffer, m); }
    const k = slot + '|' + fmt; let e = m.get(k);
    if (!e) {
      ensurePipes(fmt);
      const cb = slotCam(slot);
      e = { d: device.createBindGroup({ layout: pDepthF[fmt].getBindGroupLayout(0), entries: [
              {binding:0,resource:{buffer:cb}},{binding:1,resource:{buffer}},{binding:2,resource:{buffer:keys}},{binding:3,resource:{buffer:hist}}]}),
            r: device.createBindGroup({ layout: pRenderF[fmt].getBindGroupLayout(0), entries: [
              {binding:0,resource:{buffer:cb}},{binding:1,resource:{buffer}},{binding:2,resource:{buffer:sortedIdx}}]}) };
      m.set(k, e);
    }
    return e;
  }

  // 離屏紋理 ×2（crossfade 期間各層完整渲染到這，再合成）；尺寸變了才重建
  const pComp = (() => { const m = device.createShaderModule({ code: COMP_WGSL }); return device.createRenderPipeline({ layout: 'auto',
    vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list' } }); })();
  const prBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
  let offTex = null, offView = null, offW = 0, offH = 0, bgComp = null;
  function ensureOff(w, h) {
    if (offW === w && offH === h) return;
    if (offTex) offTex.forEach(t => t.destroy());
    offTex = [0, 1].map(() => device.createTexture({ size: [w, h], format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
    offView = offTex.map(t => t.createView());
    bgComp = device.createBindGroup({ layout: pComp.getBindGroupLayout(0), entries: [
      {binding:0,resource:offView[0]},{binding:1,resource:offView[1]},{binding:2,resource:{buffer:prBuf}}]});
    offW = w; offH = h;
  }

  // 對單一 layer 錄一輪「排序 + splat」passes，畫進 target
  function encodeLayer(enc, l, i, targetView) {
    const n = Math.min(l.count, maxCount), fmt = fmtOf(l), bg = bgsFor(l.buffer, fmt, i);
    enc.clearBuffer(hist, 0, BINS * 4);                 // 每層排序前清 histogram（encoder 內有序）
    let p = enc.beginComputePass(); p.setPipeline(pDepthF[fmt]); p.setBindGroup(0, bg.d); p.dispatchWorkgroups(Math.ceil(n/256)); p.end();
    p = enc.beginComputePass(); p.setBindGroup(0, bgScan);
    for (const { pipe, groups } of scanPasses) { p.setPipeline(pipe); p.dispatchWorkgroups(groups); } p.end();
    p = enc.beginComputePass(); p.setPipeline(pScatter); p.setBindGroup(0, scatterBGs[i]); p.dispatchWorkgroups(Math.ceil(n/256)); p.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: targetView,
      clearValue: { r:0, g:0, b:0, a:1 }, loadOp: 'clear', storeOp: 'store' }] });
    rp.setPipeline(pRenderF[fmt]); rp.setBindGroup(0, bg.r); rp.drawIndirect(drawArgs, 0); rp.end();
  }

  // layers: [{buffer, count, f16 | fmt, ranges, quant, fade}]。1 層 → 直接畫上 canvas；
  // 2 層 → 各自完整渲染到離屏紋理，再 mix(texA, texB, t) 合成（t = 第 2 層的 fade）。
  function render(view, proj, campos, near, far, layers) {
    layers = (layers || []).filter(l => l && l.buffer && l.count > 0).slice(0, 2);
    if (!layers.length) return;
    const w = canvas.width, h = canvas.height;
    layers.forEach((l, i) => {
      const ab = new ArrayBuffer(CAMSZ);
      const f32 = new Float32Array(ab);
      f32.set(view, 0); f32.set(proj, 16);
      f32.set([campos[0], campos[1], campos[2], 0], 32);
      f32.set([w, h, 0, 0], 36);
      f32.set([near, far, 0, 0], 40);
      new Uint32Array(ab, 44*4, 4).set([Math.min(l.count, maxCount), 0, 0, 0]);
      if (l.ranges) {   // baked: where this frame's records are, and how to dequantize them
        const { center, s, lo, hi, logscale } = l.quant;
        new Uint32Array(ab, 48*4, 4).set(l.ranges);
        f32.set([...center, s, ...lo, logscale[0], hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2], logscale[1]-logscale[0]], 52);
      }
      device.queue.writeBuffer(slotCam(i), 0, ab);
    });

    const enc = device.createCommandEncoder();
    if (layers.length === 1) {
      encodeLayer(enc, layers[0], 0, ctx.getCurrentTexture().createView());
    } else {
      ensureOff(w, h);
      device.queue.writeBuffer(prBuf, 0, new Float32Array([layers[1].fade ?? 0.5, 0, 0, 0]));
      encodeLayer(enc, layers[0], 0, offView[0]);
      encodeLayer(enc, layers[1], 1, offView[1]);
      const rp = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(),
        clearValue: { r:0, g:0, b:0, a:1 }, loadOp: 'clear', storeOp: 'store' }] });
      rp.setPipeline(pComp); rp.setBindGroup(0, bgComp); rp.draw(3); rp.end();
    }
    device.queue.submit([enc.finish()]);
  }

  // Storage for a pre-decoded dataset (baked.js)
  function createStore(manifest) {
    const size = manifest.count * 16;
    if (size > device.limits.maxStorageBufferBindingSize) throw new Error('the dataset is too large for this GPU');
    const buffer = device.createBuffer({ size, usage: ST | CD });
    return { buffer, write: (off, data) => device.queue.writeBuffer(buffer, off * 16, data) };
  }

  return { render, createStore };
}

// renderer.js — WebGPU 3DGS 光柵化器（與 decoder 共用 device，高斯資料留在 GPU）。
// 流程/幀：對每個 layer：depthKey(compute) → scan(compute) → scatter(compute, GPU counting sort) → splat render pass。
// 跨 clip crossfade 用「影像空間混合」：兩層各自完整渲染到離屏紋理，再 mix(texA,texB,t) 輸出——
// 亮度嚴格線性（per-gaussian 透明度淡化會因 alpha 合成的乘法性讓背景透出、造成亮暗脈動，故不採用）。
// 高斯記錄 = 17 floats（ply-ready）：[0..2]xyz [6..8]f_dc [9]opacity_logit [10..12]scale_log [13..16]quat(w,x,y,z)
const BINS = 65536;

// 高斯記錄存取器：f32 = array<f32>（17/顆）；f16 = array<u32>（9/顆，unpack2x16float）
const ACC = (f16) => f16
  ? `@group(0) @binding(1) var<storage, read> gauss: array<u32>;
fn gf(g:u32,k:u32)->f32 { let u=gauss[g*9u+(k>>1u)]; let p=unpack2x16float(u); return select(p.x, p.y, (k&1u)==1u); }`
  : `@group(0) @binding(1) var<storage, read> gauss: array<f32>;
fn gf(g:u32,k:u32)->f32 { return gauss[g*17u+k]; }`;

const depthWGSL = (f16) => `
struct Cam { view:mat4x4<f32>, proj:mat4x4<f32>, campos:vec4<f32>, vp:vec4<f32>, nf:vec4<f32>, cnt:vec4<u32> };
@group(0) @binding(0) var<uniform> cam: Cam;
${ACC(f16)}
@group(0) @binding(2) var<storage, read_write> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= cam.cnt.x) { return; }
  let vz = (cam.view * vec4<f32>(gf(i,0u), gf(i,1u), gf(i,2u), 1.0)).z;  // 相機空間 z（看向 -z）
  let depth = -vz;
  let tk = clamp((depth - cam.nf.x) / (cam.nf.y - cam.nf.x), 0.0, 1.0);
  let key = 65535u - u32(tk * 65535.0);   // 遠的 key 小 → 升序 = 遠到近
  keys[i] = key;
  atomicAdd(&hist[key], 1u);
}`;

const WGSL_SCAN = `
@group(0) @binding(0) var<storage, read> hist: array<u32>;
@group(0) @binding(1) var<storage, read_write> offs: array<u32>;
@compute @workgroup_size(1)
fn main() {
  var acc = 0u;
  for (var k=0u; k<${BINS}u; k=k+1u) { offs[k] = acc; acc = acc + hist[k]; }
}`;

const WGSL_SCATTER = `
struct Cam { view:mat4x4<f32>, proj:mat4x4<f32>, campos:vec4<f32>, vp:vec4<f32>, nf:vec4<f32>, cnt:vec4<u32> };
@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> offs: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sortedIdx: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= cam.cnt.x) { return; }
  let pos = atomicAdd(&offs[keys[i]], 1u);
  sortedIdx[pos] = i;
}`;

const renderWGSL = (f16) => `
struct Cam { view:mat4x4<f32>, proj:mat4x4<f32>, campos:vec4<f32>, vp:vec4<f32>, nf:vec4<f32>, cnt:vec4<u32> };
@group(0) @binding(0) var<uniform> cam: Cam;
${ACC(f16)}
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
  let center = vec3<f32>(gf(gi,0u), gf(gi,1u), gf(gi,2u));
  let scale = exp(vec3<f32>(gf(gi,10u), gf(gi,11u), gf(gi,12u)));
  let q = normalize(vec4<f32>(gf(gi,13u), gf(gi,14u), gf(gi,15u), gf(gi,16u)));
  let opacity = 1.0/(1.0+exp(-gf(gi,9u)));
  let rgb = vec3<f32>(gf(gi,6u), gf(gi,7u), gf(gi,8u)) * 0.28209479177387814 + 0.5;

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
  o.col = vec4<f32>(rgb, opacity);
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
  const CAMSZ = 192; // view(64)+proj(64)+campos+vp+nf+cnt(4×16)
  const cam = device.createBuffer({ size: CAMSZ, usage: GPUBufferUsage.UNIFORM | CD });

  const mkPipe = (code, ep) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: ep || 'main' } });
  const pScan = mkPipe(WGSL_SCAN), pScatter = mkPipe(WGSL_SCATTER);
  // f32 / f16 各一組 depth + render pipeline
  const pDepthF = { false: mkPipe(depthWGSL(false)), true: mkPipe(depthWGSL(true)) };
  const mkRender = (f16) => { const m = device.createShaderModule({ code: renderWGSL(f16) }); return device.createRenderPipeline({ layout: 'auto',
    vertex: { module: m, entryPoint: 'vs' },
    fragment: { module: m, entryPoint: 'fs', targets: [{ format, blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } }] },
    primitive: { topology: 'triangle-strip' } }); };
  const pRenderF = { false: mkRender(false), true: mkRender(true) };

  const bgScan = device.createBindGroup({ layout: pScan.getBindGroupLayout(0), entries: [
    {binding:0,resource:{buffer:hist}},{binding:1,resource:{buffer:offs}}]});

  // 每個 layer slot 一個 cam uniform（count/fade 不同）+ 對應的 scatter bind group（lazy 建立）
  const camBufs = [cam], scatterBGs = [];
  function slotCam(i) {
    if (!camBufs[i]) camBufs[i] = device.createBuffer({ size: CAMSZ, usage: GPUBufferUsage.UNIFORM | CD });
    if (!scatterBGs[i]) scatterBGs[i] = device.createBindGroup({ layout: pScatter.getBindGroupLayout(0), entries: [
      {binding:0,resource:{buffer:camBufs[i]}},{binding:1,resource:{buffer:keys}},{binding:2,resource:{buffer:offs}},{binding:3,resource:{buffer:sortedIdx}}]});
    return camBufs[i];
  }
  slotCam(0);
  // (frame buffer, slot, f16) → {d: depth BG, r: render BG}；frame buffer 都是預解碼常駐的，用 WeakMap 快取
  const bgCache = new WeakMap();
  function bgsFor(buffer, f16, slot) {
    let m = bgCache.get(buffer); if (!m) { m = new Map(); bgCache.set(buffer, m); }
    const k = slot + '|' + f16; let e = m.get(k);
    if (!e) {
      const cb = slotCam(slot);
      e = { d: device.createBindGroup({ layout: pDepthF[f16].getBindGroupLayout(0), entries: [
              {binding:0,resource:{buffer:cb}},{binding:1,resource:{buffer}},{binding:2,resource:{buffer:keys}},{binding:3,resource:{buffer:hist}}]}),
            r: device.createBindGroup({ layout: pRenderF[f16].getBindGroupLayout(0), entries: [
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
    const n = Math.min(l.count, maxCount), f16 = !!l.f16, bg = bgsFor(l.buffer, f16, i);
    enc.clearBuffer(hist, 0, BINS * 4);                 // 每層排序前清 histogram（encoder 內有序）
    let p = enc.beginComputePass(); p.setPipeline(pDepthF[f16]); p.setBindGroup(0, bg.d); p.dispatchWorkgroups(Math.ceil(n/256)); p.end();
    p = enc.beginComputePass(); p.setPipeline(pScan); p.setBindGroup(0, bgScan); p.dispatchWorkgroups(1); p.end();
    p = enc.beginComputePass(); p.setPipeline(pScatter); p.setBindGroup(0, scatterBGs[i]); p.dispatchWorkgroups(Math.ceil(n/256)); p.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: targetView,
      clearValue: { r:0, g:0, b:0, a:1 }, loadOp: 'clear', storeOp: 'store' }] });
    rp.setPipeline(pRenderF[f16]); rp.setBindGroup(0, bg.r); rp.draw(4, n); rp.end();
  }

  // layers: [{buffer, count, f16, fade}]。1 層 → 直接畫上 canvas；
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

  return { render };
}

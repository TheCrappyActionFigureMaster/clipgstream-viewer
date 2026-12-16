// sorter.js — Web Worker for the WebGL2 renderer: culls and depth-sorts one frame of a pre-decoded dataset on the CPU.
// Returns the record indices to draw, back to front.
// Only a few percent of a frame's Gaussians move, so the sorted lists of the still ones are kept until the camera moves
// and each new frame only sorts its moving part and merges it in.
const BINS = 65536;
let pos, lut, rad, tmpK, tmpI;             // pos: x, y, z, largest σ of every record
const hist = new Uint32Array(BINS);

function init({ count, maxFrame, quant }) {
  pos = new Float32Array(count * 4); tmpK = new Uint16Array(maxFrame); tmpI = new Uint32Array(maxFrame);
  const { center, s, lo, hi, logscale } = quant;
  lut = [0, 1, 2].map(d => Float32Array.from({ length: 65536 }, (_, i) => Math.sinh(lo[d] + i / 65535 * (hi[d] - lo[d])) * s + center[d]));
  rad = Float32Array.from({ length: 256 }, (_, i) => Math.exp(i / 255 * (logscale[1] - logscale[0]) + logscale[0]));
}
function store(offset, data) {
  const r = new Uint32Array(data), [lx, ly, lz] = lut;
  for (let i = 0, o = offset * 4; i < r.length; i += 4, o += 4) {
    const a = r[i], b = r[i + 1];
    pos[o] = lx[a & 65535]; pos[o + 1] = ly[a >>> 16]; pos[o + 2] = lz[b & 65535];
    pos[o + 3] = rad[Math.max((b >>> 16) & 255, b >>> 24, r[i + 2] & 255)];
  }
}

// Visible records of [start, start + len), far to near: { k: sort keys, i: record indices }
function sortRange({ view: v, proj, w, h, near, far }, start, len) {
  const v0 = v[0], v1 = v[1], v2 = v[2], v4 = v[4], v5 = v[5], v6 = v[6], v8 = v[8], v9 = v[9], v10 = v[10], v12 = v[12], v13 = v[13], v14 = v[14];
  const fx = proj[0], fy = proj[5], fpx = Math.max(fx * w, fy * h) * 0.5;
  const px = 2 * 2.8285 * 1.4143 / w, py = 2 * 2.8285 * 1.4143 / h, scale = 65535 / (far - near);
  hist.fill(0);
  let n = 0;
  for (let i = start, o = start * 4, end = start + len; i < end; i++, o += 4) {
    const x = pos[o], y = pos[o + 1], z = pos[o + 2];
    const depth = -(v2 * x + v6 * y + v10 * z + v14);
    if (!(depth >= near && depth <= far)) continue;
    // same conservative off-screen test as the WebGPU renderer
    const inv = 1 / depth, kx = (v0 * x + v4 * y + v8 * z + v12) * inv, ky = (v1 * x + v5 * y + v9 * z + v13) * inv;
    const sigma = Math.min(pos[o + 3] * inv * Math.sqrt(1 + kx * kx + ky * ky) * fpx + 0.55, 724);
    if (Math.abs(kx * fx) > 1 + sigma * px || Math.abs(ky * fy) > 1 + sigma * py) continue;
    const key = 65535 - ((depth - near) * scale | 0);   // far → small key → drawn first
    tmpK[n] = key; tmpI[n++] = i; hist[key]++;
  }
  for (let k = 0, acc = 0; k < BINS; k++) { const c = hist[k]; hist[k] = acc; acc += c; }
  const K = new Uint16Array(n), I = new Uint32Array(n);
  for (let j = 0; j < n; j++) { const k = tmpK[j], p = hist[k]++; K[p] = k; I[p] = tmpI[j]; }
  return { k: K, i: I };
}
function merge(a, b, keepKeys) {
  const ak = a.k, ai = a.i, bk = b.k, bi = b.i, na = ak.length, nb = bk.length;
  const I = new Uint32Array(na + nb), K = keepKeys ? new Uint16Array(na + nb) : null;
  let x = 0, n = 0;
  for (let y = 0; y < nb; y++) {
    const key = bk[y];
    while (x < na && ak[x] <= key) { if (K) K[n] = ak[x]; I[n++] = ai[x++]; }
    if (K) K[n] = key; I[n++] = bi[y];
  }
  I.set(ai.subarray(x), n); if (K) K.set(ak.subarray(x), n);
  return { k: K, i: I };
}

let cam = '', globals = null, still = new Map();   // still: clip-static offset → sorted global + clip-static records
function sortFrame(l) {
  const [g, s0, sn, m0, mn] = l.ranges;
  let base = still.get(s0);
  if (!base) {
    globals ??= sortRange(l, 0, g);
    base = merge(globals, sortRange(l, s0, sn), true);
    if (still.size > 1) still.delete(still.keys().next().value);   // playback needs two clips at most (crossfade)
    still.set(s0, base);
  }
  return merge(base, sortRange(l, m0, mn), false).i;
}

onmessage = ({ data: m }) => {
  if (m.init) init(m.init);
  else if (m.data) store(m.offset, m.data);
  else {
    const t = performance.now(), l = m.layers[0], c = [...l.view, ...l.proj, l.w, l.h, l.near, l.far].join();
    if (c !== cam) { cam = c; globals = null; still.clear(); }
    const orders = m.layers.map(sortFrame);
    postMessage({ orders, ms: performance.now() - t }, orders.map(o => o.buffer));
  }
};

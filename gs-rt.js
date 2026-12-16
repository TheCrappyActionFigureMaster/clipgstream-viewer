// gs-rt.js — all-WebGPU realtime viewer: decoder (shared device) decodes frames into GPU buffers,
// renderer sorts + rasterizes them every frame. Playback starts as soon as the first frame is decoded;
// the remaining clips stream in the background.
import { createDecoder, createSharedDevice, setAssetVersion, probeAdapter, fbuf, netStats, setDeviceLostHandler } from './decoder.js';
import { createRenderer } from './renderer.js';
import { loadBaked } from './baked.js';
import { createRendererGL, probeWebGL2 } from './renderer-gl.js';

const params = new URLSearchParams(location.search);
const KEEP = parseFloat(params.get('keep') || '0.05');
// gframes: "0-9", "0-9,20,30-35" or a plain comma list of global frame ids
function parseFrames(str) {
  const out = [];
  for (const tok of String(str).split(',')) {
    const t = tok.trim(); if (!t) continue;
    const m = t.match(/^(\d+)\s*-\s*(\d+)$/);
    if (m) { for (let i = Math.min(+m[1], +m[2]); i <= Math.max(+m[1], +m[2]); i++) out.push(i); }
    else { const n = parseInt(t); if (!isNaN(n)) out.push(n); }
  }
  return out;
}
const _gfParam = params.get('gframes');
let GFRAMES = _gfParam ? parseFrames(_gfParam) : null;   // null = every clip in the manifest

const $ = (id) => document.getElementById(id);
const logEl = $('log');
const log = (m) => { logEl.textContent = m; console.log(m); };
const progEl = $('prog'), progBar = $('progbar');
function setProgress(frac) {
  if (frac == null) { progEl.hidden = true; return; }
  progEl.hidden = false; progBar.style.width = `${Math.max(0, Math.min(1, frac)) * 100}%`;
}

// ---------- full-screen message (no WebGPU, software GPU, device lost, errors) ----------
function showMessage(title, html, buttons = []) {
  const box = $('msg');
  $('msgtitle').textContent = title;
  $('msgbody').innerHTML = html;
  const bt = $('msgbtns'); bt.replaceChildren();
  for (const b of buttons) {
    const el = document.createElement('button'); el.textContent = b.label;
    el.addEventListener('click', () => { box.hidden = true; b.onClick(); });
    bt.appendChild(el);
  }
  box.hidden = false;
}
// How to get hardware WebGPU on each desktop OS; the visitor's own OS is listed first.
const OS_HELP = {
  windows: ['Windows',
    'Use <b>Chrome</b> or <b>Edge</b> 113+ (WebGPU is on by default) and update your graphics driver. ' +
    'Make sure <i>Settings → System → Use graphics acceleration when available</i> is on. ' +
    'On laptops with two GPUs, set the browser to <i>High performance</i> in Windows <i>Settings → System → Display → Graphics</i>. ' +
    'If it still fails, enable <code>chrome://flags/#ignore-gpu-blocklist</code> (Edge: <code>edge://flags</code>) and restart the browser.'],
  mac: ['macOS',
    'Use <b>Chrome</b> or <b>Edge</b> 113+, or <b>Safari 26</b> or later — WebGPU is on by default in all of them. ' +
    'In older Safari versions, enable it under <i>Develop → Feature Flags → WebGPU</i> ' +
    '(turn on the Develop menu in <i>Settings → Advanced</i>).'],
  linux: ['Linux',
    'Chrome often blocklists the GPU on Linux. Quit Chrome completely and start it with<br>' +
    '<code>google-chrome --ignore-gpu-blocklist --enable-features=Vulkan</code><br>' +
    '(NVIDIA: use the proprietary driver).'],
};
// Chrome on Windows ignores the page's request for the fast GPU, so laptops often end up on the integrated one.
const SWITCH_GPU = 'If this computer also has an NVIDIA or AMD GPU: open Windows <i>Settings → System → Display → Graphics</i>, ' +
  'add your browser, choose <i>Options → High performance</i>, then quit the browser completely and reopen this page. ' +
  'The bottom-left corner shows which GPU is in use.';
const onWindows = /Windows/.test(navigator.userAgent);
function osHelp() {
  const ua = navigator.userAgent;
  const mine = /Windows/.test(ua) ? 'windows' : /Mac OS X|Macintosh/.test(ua) ? 'mac' : /Linux|X11|CrOS/.test(ua) ? 'linux' : null;
  const order = mine ? [mine, ...Object.keys(OS_HELP).filter(k => k !== mine)] : Object.keys(OS_HELP);
  return '<b>How to turn on WebGPU:</b><ul class="oshelp">' +
    order.map(k => `<li><b>${OS_HELP[k][0]}</b>${k === mine ? ' <i>(your system)</i>' : ''} — ${OS_HELP[k][1]}</li>`).join('') +
    '</ul>Then reload this page. Phones and tablets are not supported.';
}
const MSG = {
  'no-webgpu': ['WebGPU is not available',
    'This viewer decodes and renders everything on the GPU with <b>WebGPU</b>, which this browser does not provide.<br><br>' + osHelp()],
  'no-adapter': ['No GPU available to WebGPU',
    'The browser supports WebGPU but did not return a GPU adapter — the GPU is probably blocklisted or hardware acceleration is off.<br><br>' + osHelp()],
  'software': ['WebGPU is running on a software renderer',
    'The browser picked a CPU emulation of WebGPU (SwiftShader) instead of your graphics card, so decoding would take minutes per frame.<br><br>' + osHelp()],
};

MSG['no-gpu'] = ['No GPU available to the browser',
  'This viewer needs hardware-accelerated <b>WebGL2</b> or <b>WebGPU</b>, but the browser offers neither. ' +
  'Turn on <i>Settings → System → Use graphics acceleration when available</i>, update the graphics driver, then restart the browser and reload this page.'];
MSG['needs-webgpu'] = ['Live neural decoding needs WebGPU',
  'WebGL2 can only play <b>pre-decoded</b> datasets.'];
const glLost = () => showMessage('The GPU was lost', 'The graphics driver reset WebGL. Reloading often helps.', [{ label: 'Reload', onClick: () => location.reload() }]);
const trimUrl = (u) => (u || '').replace(/\/+$/, '');
// ---------- dataset list: datasets.json, falling back to the dev server's directory listing ----------
async function loadDatasets() {
  let list = [];
  try {
    const r = await fetch('./datasets.json', { cache: 'no-store' });
    if (r.ok) { const j = await r.json(); if (Array.isArray(j)) list = j; }
  } catch (e) {}
  try {   // local dev: python -m http.server lists ./data/ — append folders not already listed
    const r = await fetch('./data/', { cache: 'no-store' });
    if (r.ok) {
      const html = await r.text();
      const known = new Set(list.map(d => trimUrl(d.url)));
      for (const m of html.matchAll(/href="([^"?]+)\/"/g)) {
        const n = decodeURIComponent(m[1]).replace(/\/$/, '');
        if (!n || n.startsWith('.') || /[/:]/.test(n) || known.has('./data/' + n)) continue;
        known.add('./data/' + n); list.push({ name: n, url: './data/' + n });
      }
    }
  } catch (e) {}
  return list;
}

// The default dataset lives at the bare address, the others at ?data=…; #cam (the view) is kept.
const versionURL = (d) => location.pathname + (d.default ? '' : `?data=${trimUrl(d.url)}`) + location.hash;

function initPicker(list, current) {
  const ds = $('ds'), fr = $('fr'), fpsEl = $('fps'), go = $('go');
  ds.replaceChildren();
  for (const d of list) {
    const o = document.createElement('option');
    o.value = trimUrl(d.url);
    o.textContent = d.size_mb ? `${d.name} (${d.size_mb} MB)` : d.name;
    ds.appendChild(o);
  }
  if (!list.length) { const o = document.createElement('option'); o.value = ''; o.textContent = '(no datasets)'; ds.appendChild(o); }
  if (current && [...ds.options].some(o => o.value === current)) ds.value = current;
  fr.value = params.get('gframes') || '';
  go.addEventListener('click', () => {
    if (!ds.value) return;
    const q = new URLSearchParams();
    q.set('data', ds.value);
    if (fr.value.trim()) q.set('gframes', fr.value.trim());
    if (fpsEl.value) q.set('fps', fpsEl.value);
    for (const k of ['keep', 'fade', 'budget', ...(ds.value === current ? ['renderer'] : [])]) if (params.get(k) != null) q.set(k, params.get(k));
    // keep the #cam view only when reloading the same dataset
    location.href = `${location.pathname}?${q}${ds.value === current ? location.hash : ''}`;
  });
}

// ---------- minimal mat4 (column-major, matches WGSL) ----------
function perspectiveZO(fovy, aspect, near, far) {
  const f = 1/Math.tan(fovy/2), nf = 1/(near-far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,far*nf,-1, 0,0,far*near*nf,0]);
}
function lookAt(eye, ctr, up) {
  let z0=eye[0]-ctr[0],z1=eye[1]-ctr[1],z2=eye[2]-ctr[2];
  let zl=1/Math.hypot(z0,z1,z2); z0*=zl;z1*=zl;z2*=zl;
  let x0=up[1]*z2-up[2]*z1,x1=up[2]*z0-up[0]*z2,x2=up[0]*z1-up[1]*z0;
  let xl=Math.hypot(x0,x1,x2)||1; xl=1/xl; x0*=xl;x1*=xl;x2*=xl;
  let y0=z1*x2-z2*x1,y1=z2*x0-z0*x2,y2=z0*x1-z1*x0;
  return new Float32Array([x0,y0,z0,0, x1,y1,z1,0, x2,y2,z2,0,
    -(x0*eye[0]+x1*eye[1]+x2*eye[2]), -(y0*eye[0]+y1*eye[1]+y2*eye[2]), -(z0*eye[0]+z1*eye[1]+z2*eye[2]), 1]);
}
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const MB = (b) => (b / 1e6).toFixed(0);

async function main(DATA, probe, entry = {}) {
  const mr = await fetch(`${DATA}/manifest.json`, { cache: 'no-store' });
  if (!mr.ok) throw new Error(`${DATA}/manifest.json → HTTP ${mr.status}`);
  const manifest = await mr.json();
  setAssetVersion(manifest.version || '');   // cache-busting: a re-export bumps the version
  manifest._dataRoot = DATA;
  const CS = manifest.clip_size;
  if (!GFRAMES) {
    GFRAMES = [];
    for (const cl of manifest.clips) { const b = cl.id * CS; for (let k = 0; k < CS; k++) GFRAMES.push(b + k); }
  }
  const TOTAL = GFRAMES.length;
  const fpsInput = $('fps');
  if (!params.get('fps')) fpsInput.value = String(entry.fps || manifest.fps || 24);
  if (manifest.title) document.title = `${manifest.title} — ClipGStream WebGPU viewer`;

  const canvas = $('c');
  const dpr = Math.min(devicePixelRatio || 1, probe.integrated ? 1 : 1.5);
  let drawn = '';   // what is on screen; '' = must redraw
  function resize() {
    const w = Math.max(1, Math.floor(innerWidth * dpr)), h = Math.max(1, Math.floor(innerHeight * dpr));
    if (canvas.width === w && canvas.height === h) return;   // setting the size clears the canvas
    canvas.width = w; canvas.height = h; drawn = '';
  }
  resize(); addEventListener('resize', resize);

  const baked = manifest.format === 'baked16';   // pre-decoded Gaussians: no networks to run
  if (probe.webgl && !baked) {
    log('This dataset needs WebGPU');
    showMessage(...MSG['needs-webgpu'], [{ label: 'Use WebGPU', onClick: () => { const q = new URLSearchParams(location.search); q.set('renderer', 'webgpu'); location.href = `${location.pathname}?${q}${location.hash}`; } }]);
    return;
  }
  const device = probe.webgl ? null : await createSharedDevice(log, 512 << 20, probe.adapter);
  const renderer = probe.webgl
    ? createRendererGL(canvas, { onLost: glLost, onError: (e) => { log('Error: ' + e.message); console.error(e); } })
    : createRenderer(device, canvas, baked ? manifest.count : 5_000_000);

  // ---- camera framing from the reference anchors (1%..99% percentile box ignores outliers) ----
  let ctr, size;
  if (baked) { ctr = [...manifest.box.center]; size = manifest.box.size; }
  else {
  const firstClip = manifest.clips.find(x => x.id === Math.floor(GFRAMES[0] / CS)) || manifest.clips[0];
  const bref = (firstClip.base && manifest.bases && manifest.bases[firstClip.base]) || manifest.base;
  const apath = bref ? `${DATA}/${bref.dir}/anchor.f32` : `${DATA}/${firstClip.dir}/anchor.f32`;
  const anchor = new Float32Array(await fbuf(apath, { shared: true })), NA = anchor.length / 3;
  const mn = [0,0,0], mx = [0,0,0];
  for (let d = 0; d < 3; d++) {
    const a = new Float32Array(NA);
    for (let j = 0; j < NA; j++) a[j] = anchor[j*3+d];
    a.sort();
    mn[d] = a[Math.floor(NA*0.01)]; mx[d] = a[Math.floor(NA*0.99)];
  }
  ctr = [(mn[0]+mx[0])/2, (mn[1]+mx[1])/2, (mn[2]+mx[2])/2];
  size = Math.max(mx[0]-mn[0], mx[1]-mn[1], mx[2]-mn[2]) || 1;
  }

  // ---- frame store (filled progressively) + cross-clip crossfade segments ----
  // Crossfade: a segment is a run of consecutive frames from the same clip. Around each boundary the
  // old segment fades out while the new one fades in (image-space mix) to hide clip-to-clip jumps.
  // ?fade=N sets the half window in frames (0 = off, default 1).
  const frames = [];
  const FADEH = Math.max(0, parseInt(params.get('fade') ?? '1', 10) || 0);
  let segs = [], segOf = new Int32Array(0);
  function rebuildSegs() {
    segs = [];
    frames.forEach((f, i) => { const c = Math.floor(f.gf / CS);
      if (!segs.length || segs[segs.length-1].clip !== c) segs.push({ start: i, end: i, clip: c });
      else segs[segs.length-1].end = i; });
    segOf = new Int32Array(frames.length);
    segs.forEach((s, si) => { for (let i = s.start; i <= s.end; i++) segOf[i] = si; });
  }
  const asLayer = (f, fade) => ({ ...f, fade });
  const segLen = si => segs[si].end - segs[si].start + 1;
  const boundH = (a, b) => Math.min(FADEH, segLen(a) >> 1, segLen(b) >> 1);
  function layersFor(i) {
    const fr = frames[i];
    if (!FADEH) return [asLayer(fr, 1)];
    const si = segOf[i], s = segs[si];
    const p = i - s.start, r = s.end - i;
    if (si + 1 < segs.length) {                              // segment tail: fade out, next segment fades in
      const H = boundH(si, si + 1);
      if (H && r < H) { const t = (H - r) / (2 * H + 1);
        return [asLayer(fr, 1 - t), asLayer(frames[segs[si+1].start], t)]; }
    }
    if (si > 0) {                                            // segment head: previous segment fades out
      const H = boundH(si - 1, si);
      if (H && p < H) { const t = (H + p + 1) / (2 * H + 1);
        return [asLayer(frames[segs[si-1].end], 1 - t), asLayer(fr, t)]; }
    }
    return [asLayer(fr, 1)];
  }

  // ---- background decode: one clip at a time, freeing each clip's parameters after its frames are decoded ----
  // GPU memory budget for decoded frames (GB). Default is conservative on integrated / mobile GPUs.
  const BUDGET = (parseFloat(params.get('budget')) || probe.budgetGB) * 1e9;
  const totalBytes = manifest.total_bytes || 0;
  let loadDone = false, stopReason = '';
  function status(extra = '') {
    const dl = totalBytes ? `${MB(netStats.bytes)} / ${MB(totalBytes)} MB` : `${MB(netStats.bytes)} MB`;
    log(`Loading… ${dl} · ${baked ? 'ready' : 'decoded'} ${frames.length}/${TOTAL} frames${extra ? ' · ' + extra : ''}`);
    // half download, half decode (decode trails the download of each clip)
    setProgress(totalBytes ? 0.5 * Math.min(1, netStats.bytes / totalBytes) + 0.5 * frames.length / TOTAL : frames.length / TOTAL);
  }
  function finished() {
    if (!frames.length) throw new Error(stopReason || 'no frames could be decoded');
    const hint = /memory/.test(stopReason) ? '; try ?budget=GB' : '';
    const partial = frames.length < TOTAL ? ` (${frames.length}/${TOTAL} frames — ${stopReason || 'some clips missing'}${hint})` : '';
    log(`${manifest.title || 'ClipGStream'} · ${frames.length} frames${partial}\n` +
        'drag: orbit · right-drag / shift-drag: pan · wheel / pinch: zoom · space: play/pause');
  }
  async function loadAllBaked() {
    status();
    try {
      await loadBaked(manifest, DATA, renderer.createStore(manifest), GFRAMES, (f) => frames.push(f), () => { rebuildSegs(); seek.max = frames.length - 1; status(); });
    } catch (e) { console.warn('loading failed', e); stopReason = `loading failed: ${e.message}`; }
    finally { loadDone = true; setProgress(null); }
    finished();
  }
  async function decodeAll() {
    let bytes = 0, curDec = null, curClip = -1;
    try {
      for (let i = 0; i < GFRAMES.length; i++) {
        const gf = GFRAMES[i], c = Math.floor(gf / CS), t = (gf % CS) / CS;
        if (c !== curClip) {
          if (curDec) { curDec.destroy(); curDec = null; curClip = -1; }
          const clip = manifest.clips.find(x => x.id === c);
          if (!clip) { console.warn(`clip ${c} not in manifest, skipping frame ${gf}`); continue; }
          status(`clip ${c}`);
          let err = null;
          for (let attempt = 0; attempt < 3 && !curDec; attempt++) {   // retry transient network errors
            device.pushErrorScope('out-of-memory');
            err = null;
            try { curDec = await createDecoder(clip, `${DATA}/${clip.dir}`, manifest, () => status(`clip ${c}`), device); }
            catch (e) { err = e; console.warn('createDecoder failed', e); }
            if (await device.popErrorScope()) { if (curDec) curDec.destroy(); curDec = null; err = null; break; }
            if (!curDec && attempt < 2) await new Promise(r => setTimeout(r, 1000 * (attempt + 1)));
          }
          if (!curDec) { stopReason = err ? `failed to load clip ${c}: ${err.message}` : 'out of GPU memory'; break; }
          curClip = c;
        }
        device.pushErrorScope('out-of-memory');
        let res = null;
        let derr = null;
        try { res = await curDec.decodeToGPU(t, KEEP); } catch (e) { derr = e; console.warn('decode failed', e); }
        if (await device.popErrorScope()) { stopReason = 'out of GPU memory'; break; }
        if (!res) { stopReason = `decode failed: ${derr ? derr.message : 'unknown error'}`; break; }
        bytes += res.count * (res.f16 ? 9 : 17) * 4;
        frames.push({ buffer: res.buffer, count: res.count, f16: res.f16, gf });
        rebuildSegs();
        seek.max = frames.length - 1;
        status(`clip ${c}`);
        if (bytes > BUDGET && i + 1 < GFRAMES.length) { stopReason = `GPU memory budget ${BUDGET / 1e9} GB reached`; break; }
      }
    } finally {
      if (curDec) curDec.destroy();
      loadDone = true;
      setProgress(null);
    }
    finished();
  }

  // ---- orbit camera (up = [0,-1,0]); left drag orbits, right/shift drag pans, wheel/pinch zooms ----
  let az = 0, el = 0.15, radius = 1.5 * size;
  // Initial view: #cam=az,el,radius,cx,cy,cz in the URL (updated as you move, so a view can be shared),
  // else datasets.json "camera" for this dataset, else the auto framing above.
  const camFrom = (arr) => { if (!arr || arr.length < 3 || arr.some(v => !isFinite(v))) return false;
    [az, el, radius] = arr; if (arr.length >= 6) { ctr[0] = arr[3]; ctr[1] = arr[4]; ctr[2] = arr[5]; } return true; };
  const hashCam = new URLSearchParams(location.hash.slice(1)).get('cam');
  camFrom(hashCam && hashCam.split(',').map(Number)) || camFrom(entry.camera);
  let camTimer = 0;
  function saveCam() {   // throttled: write the current view into the URL hash
    clearTimeout(camTimer);
    camTimer = setTimeout(() => {
      const r = (v) => +v.toFixed(3);
      history.replaceState(null, '', `${location.pathname}${location.search}#cam=${[az, el, radius, ...ctr].map(r).join(',')}`);
    }, 300);
  }
  let drag = false, pan = false, px = 0, py = 0;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => { drag = true; pan = e.button === 2 || e.shiftKey; px = e.clientX; py = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointerup', () => drag = false);
  canvas.addEventListener('pointercancel', () => drag = false);
  function panBy(dx, dy) {   // move the look-at centre; the eye follows
    const fx = -Math.cos(el)*Math.sin(az), fy = -Math.sin(el), fz = -Math.cos(el)*Math.cos(az);
    let rx = fz, ry = 0, rz = -fx; const rl = Math.hypot(rx, ry, rz) || 1; rx /= rl; rz /= rl;
    const ux = ry*fz - rz*fy, uy = rz*fx - rx*fz, uz = rx*fy - ry*fx;
    const k = radius * 0.0015;
    ctr[0] += -dx*k*rx + dy*k*ux; ctr[1] += -dx*k*ry + dy*k*uy; ctr[2] += -dx*k*rz + dy*k*uz;
  }
  canvas.addEventListener('pointermove', e => { if (!drag) return;
    const dx = e.clientX - px, dy = e.clientY - py; px = e.clientX; py = e.clientY;
    if (pan) panBy(dx, dy);
    else { az += dx * 0.005; el -= dy * 0.005; el = Math.max(-1.5, Math.min(1.5, el)); }
    saveCam();
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    // trackpad pinch arrives as ctrl+wheel; plain wheel / two-finger scroll zooms too
    radius *= Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.001));
    saveCam();
  }, { passive: false });

  let playing = true, cur = 0, shown = -1, lastSwap = performance.now();

  // optional audio, only when the manifest names a file
  const audio = manifest.audio ? new Audio(`${DATA}/${manifest.audio}`) : null; let hasAudio = false;
  if (audio) { audio.addEventListener('canplay', () => { hasAudio = true; }); audio.addEventListener('error', () => { hasAudio = false; }); }
  const fps = () => Math.max(0.1, parseFloat(fpsInput.value) || entry.fps || manifest.fps || 24);
  function syncAudio() { if (hasAudio) { try { audio.currentTime = cur / fps(); } catch (e) {} } }

  const seek = $('seek'), frmlbl = $('frmlbl');
  seek.max = 0;
  seek.addEventListener('input', () => { cur = Math.min(+seek.value, frames.length - 1); shown = -1; lastSwap = performance.now(); syncAudio(); });

  const ppBtn = $('playpause'), rsBtn = $('restart');
  function setPlaying(p) { playing = p; ppBtn.textContent = p ? '⏸' : '▶';
    if (audio) { if (p) { syncAudio(); audio.play().catch(() => {}); } else audio.pause(); } }
  ppBtn.addEventListener('click', () => setPlaying(!playing));
  rsBtn.addEventListener('click', () => { cur = 0; shown = -1; lastSwap = performance.now(); syncAudio(); if (playing && audio) audio.play().catch(() => {}); });
  const typing = (t) => (t.tagName === 'INPUT' && t.type !== 'range') || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT';
  addEventListener('keydown', e => { if (e.code === 'Space' && !typing(e.target)) { e.preventDefault(); setPlaying(!playing); } });
  $('ctrl').hidden = false;

  let decodeErr = null;
  (baked ? loadAllBaked() : decodeAll()).catch(e => { decodeErr = e; log('Error: ' + e.message); console.error(e); });

  function loop() {
    if (decodeErr) return;
    const now = performance.now();
    if (frames.length) {
      if (playing && now - lastSwap >= 1000 / fps()) {
        let nxt = cur + 1;
        if (nxt >= frames.length) nxt = loadDone ? 0 : cur;   // still streaming: hold the last decoded frame
        if (nxt === 0 && cur !== 0 && audio && hasAudio) { try { audio.currentTime = 0; audio.play().catch(() => {}); } catch (e) {} }
        cur = nxt;
        lastSwap += 1000 / fps();   // keep the average rate: 24 fps on a 60 Hz screen alternates 2 and 3 refreshes
        if (now - lastSwap > 250) lastSwap = now;   // after a pause or a stall, do not fast-forward
      }
      const fr = frames[cur];
      if (shown !== cur || !loadDone) { shown = cur; seek.value = cur; frmlbl.textContent = `${cur + 1} / ${loadDone ? frames.length : TOTAL}`; }
      // Redraw only when the frame or the view changed: sorting + blending the same picture again is wasted GPU time.
      const layers = layersFor(cur);
      const want = [az, el, radius, ...ctr, ...layers.flatMap(l => [l.gf, l.fade])].join();
      if (want === drawn && !renderer.dirty) { requestAnimationFrame(loop); return; }
      drawn = want;
      const eye = [ctr[0] + radius*Math.cos(el)*Math.sin(az), ctr[1] + radius*Math.sin(el), ctr[2] + radius*Math.cos(el)*Math.cos(az)];
      const view = lookAt(eye, ctr, [0, -1, 0]);
      const near = Math.max(0.01, radius - size), far = radius + size;
      renderer.render(view, perspectiveZO(1.0, canvas.width / canvas.height, near, far), eye, near, far, layers);
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
}

// Each dataset names its renderer in datasets.json ("webgl2" or "webgpu"); ?renderer= overrides it.
// WebGL2 can only play pre-decoded datasets; if it is missing, WebGPU plays them instead.
async function pickGPU(want) {
  if (want !== 'webgl2') return probeAdapter();
  const gl = probeWebGL2();
  if (gl.ok && !gl.software) return { ...gl, webgl: true };
  const gpu = await probeAdapter();
  return gpu.ok && !gpu.software ? gpu : { ok: false, reason: 'no-gpu' };
}

async function boot() {
  let probe = null;
  const list = await loadDatasets();
  const DATA = trimUrl(params.get('data')) || trimUrl((list.find(d => d.default) || list[0] || {}).url);
  initPicker(list, DATA);
  const entry = list.find(d => trimUrl(d.url) === DATA) || {};
  // link to the other version of the demo, keeping the current view
  const other = list.find(d => d.link && d.renderer !== entry.renderer);
  if (entry.link && other) {
    const a = $('other'); a.textContent = `Switch to the ${other.link}`; a.hidden = false;
    a.addEventListener('click', () => { a.href = versionURL(other); });
    a.href = versionURL(other);
  }
  // offered whenever WebGPU fails
  const light = list.find(d => d.renderer === 'webgl2');
  const toWebGL2 = () => light && !probe?.webgl ? [{ label: `Use the ${light.link || 'WebGL2 version'}`, onClick: () => { location.href = versionURL(light); } }] : [];

  setDeviceLostHandler((info) => {
    if (info.reason === 'destroyed') return;
    const why = probe?.integrated
      ? 'The browser is using the <b>integrated Intel GPU</b>, whose driver failed.' + (onWindows ? '<br><br>' + SWITCH_GPU : '')
      : 'The graphics driver reset, for example because it ran out of memory or a frame took too long. Reloading often helps.';
    showMessage('The GPU device was lost', `${why}<br><br>Driver message: <code>${esc((info.message || info.reason || 'unknown').slice(0, 300))}</code>`,
      [{ label: 'Reload', onClick: () => location.reload() }, ...toWebGL2()]);
  });

  probe = await pickGPU(params.get('renderer') || entry.renderer || 'webgpu');
  const gpuEl = $('gpu');
  if (!probe.ok) {
    gpuEl.textContent = 'GPU: unavailable'; gpuEl.style.color = '#f55';
    log('No usable GPU');
    showMessage(...MSG[probe.reason], probe.reason === 'no-gpu' ? [] : toWebGL2());
    return;
  }
  const info = probe.info;
  const gpuName = probe.webgl ? `${probe.name} (WebGL2)` : `${info.vendor || '?'} / ${info.architecture || info.description || info.device || '?'}`;
  gpuEl.textContent = `GPU: ${gpuName}` + (probe.software ? ' — software emulation!' : '');
  gpuEl.style.color = probe.software ? '#f55' : '#5f5';
  if (probe.integrated) {
    gpuEl.textContent += ' — integrated GPU, may be slow'; gpuEl.style.color = '#fc5';
    if (onWindows) {
      const b = document.createElement('button'); b.textContent = 'Use my other GPU'; b.className = 'link';
      b.addEventListener('click', () => showMessage('Switching to the dedicated GPU', SWITCH_GPU, [{ label: 'Close', onClick: () => {} }]));
      gpuEl.append(' ', b);
    }
  }
  if (!DATA) { log('No dataset found. Put an exported dataset under data/ or list it in datasets.json.'); return; }
  const start = () => main(DATA, probe, entry).catch(e => { log('Error: ' + e.message); console.error(e);
    showMessage('Could not load the dataset', `${esc(e.message)}<br><br>Data URL: <code>${esc(DATA)}</code>`); });
  if (probe.software) { showMessage(...MSG.software, toWebGL2()); return; }
  start();
}
boot();

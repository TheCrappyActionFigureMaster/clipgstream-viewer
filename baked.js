// baked.js — loader for pre-decoded datasets (manifest.format === "baked16"): no neural networks at runtime.
// All 16-byte records live in ONE store (WebGPU: buffer, WebGL2: texture). A frame is three ranges of it:
// [global] + [this clip's static part] + [this frame's moving part], so a frame costs no extra memory.
import { fetchBuf } from './decoder.js';

// store.write(recordOffset, arrayBuffer) uploads records and may take ownership of the array buffer.
export async function loadBaked(manifest, root, store, gframes, onFrame, onProgress) {
  const get = async (file) => {   // retry transient network errors
    for (let k = 0; ; k++) {
      try { return await fetchBuf(`${root}/${file}`); }
      catch (e) { if (k >= 2) throw e; await new Promise(r => setTimeout(r, 1000 * (k + 1))); }
    }
  };
  const CS = manifest.clip_size, wanted = new Map();   // clip id → its requested frames, in playback order
  for (const gf of gframes) { const c = Math.floor(gf / CS); if (!wanted.has(c)) wanted.set(c, []); wanted.get(c).push(gf); }
  const clips = [...wanted.keys()].map(id => manifest.clips.find(c => c.id === id)).filter(Boolean);
  const start = (i) => { if (i >= clips.length) return null; const p = get(clips[i].file); p.catch(() => {}); return p; };

  const globalReq = get(manifest.global.file); let next = start(0);
  store.write(0, await globalReq);
  const G = manifest.global.count; let off = G;
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i], data = await next;
    next = start(i + 1);   // fetch the next clip while this one is uploaded
    const records = data.byteLength / 16;
    store.write(off, data);
    for (const gf of wanted.get(c.id)) {
      const k = gf - c.id * CS; let o = off + c.static;
      for (let j = 0; j < k; j++) o += c.frames[j];
      onFrame({ buffer: store.buffer, fmt: 'baked', count: G + c.static + c.frames[k], ranges: [G, off, c.static, o], quant: manifest.quant, gf });
    }
    off += records;
    onProgress(c.id);
  }
}

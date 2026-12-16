// renderer-gl.js — WebGL2 renderer for pre-decoded datasets, used when WebGPU is not available.
// WebGL2 has no compute shaders: sorting runs in a Web Worker (sorter.js); records live in one integer texture.
// Projection, blending and crossfade match renderer.js.
const VS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D rec; uniform mat4 view, proj; uniform vec2 vp; uniform vec4 qc, qlo, qsz;
layout(location=0) in uint gi;
out vec4 col; out vec2 xy;
void main() {
  int W = textureSize(rec, 0).x;
  uvec4 r = texelFetch(rec, ivec2(int(gi) % W, int(gi) / W), 0);
  vec3 u = vec3(r.x & 0xffffu, r.x >> 16u, r.y & 0xffffu) / 65535.0;
  vec3 center = sinh(qlo.xyz + u * qsz.xyz) * qc.w + qc.xyz;
  vec3 s = exp(vec3((r.y >> 16u) & 0xffu, r.y >> 24u, r.z & 0xffu) / 255.0 * qsz.w + qlo.w);
  uint p = r.z >> 8u;
  vec3 k = (vec3((p >> 2u) & 127u, (p >> 9u) & 127u, (p >> 16u) & 127u) / 127.0 * 2.0 - 1.0) * 0.70710678;
  float m = sqrt(max(0.0, 1.0 - dot(k, k)));
  uint big = p & 3u;
  vec4 q = big == 0u ? vec4(m, k) : big == 1u ? vec4(k.x, m, k.yz) : big == 2u ? vec4(k.xy, m, k.z) : vec4(k, m);
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(1.0-2.0*(y*y+z*z), 2.0*(x*y+w*z), 2.0*(x*z-w*y),
                2.0*(x*y-w*z), 1.0-2.0*(x*x+z*z), 2.0*(y*z+w*x),
                2.0*(x*z+w*y), 2.0*(y*z-w*x), 1.0-2.0*(x*x+y*y));
  col = vec4(r.w & 0xffu, (r.w >> 8u) & 0xffu, (r.w >> 16u) & 0xffu, r.w >> 24u) / 255.0;

  // EWA: 2D covariance = M·Mᵀ with M = J · view · R · diag(s)
  vec4 t = view * vec4(center, 1.0);
  vec2 f = vec2(proj[0][0], proj[1][1]) * vp * 0.5;
  mat3 A = mat3(view) * R;
  A[0] *= s.x; A[1] *= s.y; A[2] *= s.z;
  vec3 rx = (vec3(A[0].x, A[1].x, A[2].x) - vec3(A[0].z, A[1].z, A[2].z) * t.x / t.z) * f.x / t.z;
  vec3 ry = (vec3(A[0].y, A[1].y, A[2].y) - vec3(A[0].z, A[1].z, A[2].z) * t.y / t.z) * f.y / t.z;
  float c0 = dot(rx, rx) + 0.3, c1 = dot(rx, ry), c2 = dot(ry, ry) + 0.3;
  float mid = 0.5 * (c0 + c2), rad = sqrt(max(0.0, mid * mid - (c0 * c2 - c1 * c1)));
  vec2 dir = normalize(vec2(c1, mid + rad - c0) + vec2(1e-6, 0.0));
  vec2 major = min(sqrt(2.0 * (mid + rad)), 1024.0) * dir;
  vec2 minor = min(sqrt(2.0 * max(mid - rad, 0.0)), 1024.0) * vec2(dir.y, -dir.x);
  xy = vec2((gl_VertexID & 1) == 1 ? 2.0 : -2.0, (gl_VertexID & 2) == 2 ? 2.0 : -2.0);
  vec4 c = proj * t;
  gl_Position = c.w <= 0.0 ? vec4(0.0, 0.0, 2.0, 1.0) : vec4(c.xy / c.w + (xy.x * major + xy.y * minor) / vp * 2.0, 0.0, 1.0);
}`;
const FS = `#version 300 es
precision highp float;
in vec4 col; in vec2 xy; out vec4 o;
void main() { float A = -dot(xy, xy); if (A < -4.0) discard; float a = exp(A) * col.a; o = vec4(col.rgb * a, a); }`;
const COMP_VS = `#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }`;
const COMP_FS = `#version 300 es
precision highp float; uniform sampler2D a, b; uniform float t; out vec4 o;
void main() { ivec2 c = ivec2(gl_FragCoord.xy); o = mix(texelFetch(a, c, 0), texelFetch(b, c, 0), t); }`;

const CTX = { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: 'high-performance' };

// Is there a hardware WebGL2 GPU? Uses a throw-away canvas.
export function probeWebGL2() {
  const gl = document.createElement('canvas').getContext('webgl2', CTX);
  if (!gl) return { ok: false };
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return { ok: true, name, software: /swiftshader|llvmpipe|softpipe|basic render/i.test(name), integrated: /intel/i.test(name) && !/\barc\b/i.test(name) };
}

export function createRendererGL(canvas, { onLost, onError } = {}) {
  const gl = canvas.getContext('webgl2', CTX);
  if (!gl) throw new Error('WebGL2 is not available');
  canvas.addEventListener('webglcontextlost', () => onLost?.());
  function program(vs, fs, names) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error('WebGL2 shader: ' + gl.getShaderInfoLog(s));
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error('WebGL2 program: ' + gl.getProgramInfoLog(p));
    return { p, u: Object.fromEntries(names.map(n => [n, gl.getUniformLocation(p, n)])) };
  }
  const splat = program(VS, FS, ['rec', 'view', 'proj', 'vp', 'qc', 'qlo', 'qsz']);
  const comp = program(COMP_VS, COMP_FS, ['a', 'b', 't']);
  gl.disable(gl.DEPTH_TEST); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.clearColor(0, 0, 0, 1);

  const tex = gl.createTexture(), emptyVAO = gl.createVertexArray();
  let width = 0, quant = null;
  // draw lists: one index buffer per crossfade layer
  const lists = [0, 1].map(() => {
    const vao = gl.createVertexArray(), vbo = gl.createBuffer();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(0, 1);
    return { vao, vbo, n: 0 };
  });

  const worker = new Worker(new URL('./sorter.js', import.meta.url));
  let busy = null, sorted = null, want = null, lastKey = '', drawnKey = '';   // sort in flight / what `lists` holds / latest request
  const stats = { sortMs: 0, sorts: 0 };
  const self = { render, createStore, stats, dirty: false };
  worker.onerror = (e) => onError?.(new Error('sorting failed: ' + e.message));
  worker.onmessage = ({ data }) => {
    data.orders.forEach((o, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, lists[i].vbo); gl.bufferData(gl.ARRAY_BUFFER, o, gl.STREAM_DRAW); lists[i].n = o.length;
    });
    stats.sortMs = data.ms; stats.sorts++;
    sorted = busy; busy = null; self.dirty = true;
    request();   // the view may have moved on meanwhile
  };
  function request() {
    if (busy || !want || want.key === lastKey) return;
    busy = want; lastKey = want.key;
    const { view, proj, near, far, w, h } = want;
    worker.postMessage({ layers: want.layers.map(l => ({ view, proj, near, far, w, h,
      ranges: [...l.ranges, l.count - l.ranges[0] - l.ranges[2]] })) });
  }

  // GPU texture + worker copy of all records
  function createStore(manifest) {
    const { count } = manifest; quant = manifest.quant;
    const max = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    width = Math.min(max, 4096);
    const height = Math.ceil(count / width);
    if (height > max) throw new Error('the dataset is too large for this GPU');
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, width, height);
    if (gl.getError() === gl.OUT_OF_MEMORY) throw new Error('not enough GPU memory');
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    const maxFrame = manifest.global.count + Math.max(...manifest.clips.map(c => c.static + Math.max(...c.frames)));
    worker.postMessage({ init: { count, maxFrame, quant } });
    return { write(off, data) {
      const a = new Uint32Array(data), n = a.length / 4;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      for (let i = 0; i < n;) {   // partial first row, full rows, partial last row
        const x = (off + i) % width, y = Math.floor((off + i) / width);
        const rows = x ? 0 : Math.floor((n - i) / width), m = rows ? rows * width : Math.min(width - x, n - i);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, rows ? width : m, rows || 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, a, i * 4);
        i += m;
      }
      worker.postMessage({ offset: off, data }, [data]);
    } };
  }

  let off = null;
  function offscreen(w, h) {
    if (off && off.w === w && off.h === h) return off;
    if (off) off.t.forEach(o => { gl.deleteTexture(o.tex); gl.deleteFramebuffer(o.fb); });
    off = { w, h, t: [0, 1].map(() => {
      const t = gl.createTexture(), fb = gl.createFramebuffer();
      gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      return { tex: t, fb };
    }) };
    return off;
  }
  function drawList(l, fb, { view, proj, w, h }) {
    const { center, s, lo, hi, logscale } = quant, u = splat.u;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, w, h); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(splat.p); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(u.rec, 0);
    gl.uniformMatrix4fv(u.view, false, view); gl.uniformMatrix4fv(u.proj, false, proj); gl.uniform2f(u.vp, w, h);
    gl.uniform4f(u.qc, ...center, s); gl.uniform4f(u.qlo, ...lo, logscale[0]);
    gl.uniform4f(u.qsz, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], logscale[1] - logscale[0]);
    gl.enable(gl.BLEND); gl.bindVertexArray(l.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, l.n); gl.disable(gl.BLEND);
  }

  // Asks for a sort of this view and draws the newest finished one with the current camera.
  // `dirty` turns true when a newer sort has arrived, i.e. render() should be called again.
  function render(view, proj, campos, near, far, layers) {
    layers = layers.slice(0, 2);
    const w = canvas.width, h = canvas.height, camKey = [...view, ...proj, w, h].join();
    want = { view, proj, near, far, w, h, layers, camKey, key: camKey + '|' + layers.map(l => l.gf).join() };
    request();
    self.dirty = false;
    if (!sorted) return;
    const fade = (sorted.layers.length === 2) && ((layers.length === 2 && layers[1].gf === sorted.layers[1].gf ? layers[1] : sorted.layers[1]).fade ?? 0.5);
    // waiting for the sort of a new frame: the picture on screen is still right, do not draw it twice
    const key = [stats.sorts, camKey, fade].join('|');
    if (key === drawnKey) return;
    drawnKey = key;
    if (fade === false) return drawList(lists[0], null, want);
    const o = offscreen(w, h);
    drawList(lists[0], o.t[0].fb, want); drawList(lists[1], o.t[1].fb, want);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.useProgram(comp.p); gl.bindVertexArray(emptyVAO);
    o.t.forEach((x, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, x.tex); });
    gl.uniform1i(comp.u.a, 0); gl.uniform1i(comp.u.b, 1); gl.uniform1f(comp.u.t, fade);
    gl.drawArrays(gl.TRIANGLES, 0, 3); gl.activeTexture(gl.TEXTURE0);
  }
  return self;
}

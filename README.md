# ClipGStream WebGPU Viewer

**▶ Live demo: https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/**

A zero-dependency, **all-WebGPU** real-time player for streamable dynamic **4D Gaussian Splatting**
produced by [ClipGStream](https://github.com/liangjie1999/ClipGStream) (CVPR 2026).
Decoding (4D hash grid + MLPs), depth sorting and rasterization all run on the GPU — no CPU readback,
no WASM, no third-party libraries.

The demo streams a 170-frame Kung Fu sequence (262 MB) and starts playing as soon as the first frame is decoded.

## Requirements

- A desktop browser with **WebGPU** on a real GPU: Chrome / Edge 113+ on Windows, macOS or ChromeOS.
  On Linux, WebGPU usually has to be enabled with the flags below. Other browsers with WebGPU may work but are untested.
- A discrete GPU is recommended. The full demo keeps about 5 GB of decoded frames in GPU memory.
  The default budget is 8 GB on discrete GPUs, half the system RAM (up to 4 GB) on Apple Silicon and 1.5 GB on
  other integrated GPUs; when it is reached the viewer plays a shorter loop (override with `?budget=GB`).
- Phones and tablets are not supported.

### Turning on WebGPU

The viewer checks for a hardware WebGPU adapter before downloading anything and shows these steps if it finds none.

- **Windows** — Chrome or Edge 113+ (on by default). Update the graphics driver and keep
  *Settings → System → Use graphics acceleration when available* on. On laptops with two GPUs, set the browser to
  *High performance* in Windows *Settings → System → Display → Graphics*. If it still fails, enable
  `chrome://flags/#ignore-gpu-blocklist` (Edge: `edge://flags`) and restart the browser.
- **macOS** — Chrome or Edge 113+, or Safari 26 and later (on by default). In older Safari versions enable
  *Develop → Feature Flags → WebGPU* (turn on the Develop menu in *Settings → Advanced*).
- **Linux** — Chrome often blocklists the GPU and silently falls back to a software WebGPU (SwiftShader), which is
  thousands of times slower. Quit Chrome completely and start it with

  ```bash
  google-chrome --ignore-gpu-blocklist --enable-features=Vulkan
  ```

  (NVIDIA: use the proprietary driver). `chrome://gpu` should then report WebGPU as *Hardware accelerated*.

## Controls

| Input | Action |
|---|---|
| left drag | orbit |
| right drag / shift + drag | pan |
| wheel / trackpad pinch | zoom |
| space, ⏸ | play / pause |
| timeline | seek |

URL parameters: `data=<url>` (dataset folder, may be another origin with CORS), `gframes=0-49,100-119`
(global frames to play), `fps=24`, `budget=8` (GB of GPU memory for decoded frames), `keep=0.05`
(opacity threshold), `fade=1` (cross-clip crossfade half-window in frames, `0` = off), `#cam=…` (initial view).

## Run locally

```bash
git clone https://github.com/TheCrappyActionFigureMaster/clipgstream-viewer
cd clipgstream-viewer
git clone --depth 1 -b demo-data https://github.com/TheCrappyActionFigureMaster/clipgstream-viewer data
rm -rf data/.git
python -m http.server 8080     # any static file server works
# open http://localhost:8080/
```

Datasets are listed in `datasets.json`; on `python -m http.server` any extra folder under `data/` is listed too.
Each entry: `{"name", "url", "size_mb", "fps", "default", "camera": [az, el, radius, cx, cy, cz]}` —
`size_mb` is shown in the picker, `fps` is the default playback rate, `camera` the initial view
(copy it from the `#cam=` part of the URL after framing the scene).

---

## How it works — from video to the browser

Each step in one paragraph; details follow in the sections below.

1. **Train (ClipGStream, CUDA).** Multi-view video of a dynamic scene is cut into short *clips* of
   `clip_size` frames (10 here). The first clip is the **reference**: a full set of *anchors* (3D points with a
   learned static feature) that every later clip reuses. Each later **source clip** only adds the anchors it
   needs (a residual) and learns its own motion field — a 4D (x, y, z, t) multi-resolution hash grid followed by
   a tiny MLP. Four shared *decode MLPs* turn an anchor's features into Gaussians. This is the GOP idea from
   video coding: one key frame, then cheap differences.

2. **Export (exporter in the training repo, CUDA — not part of this repo).** The trained PyTorch /
   tiny-cuda-nn model is converted into plain binary arrays a browser can upload to the GPU: anchors as f32,
   static features and scales as f16, each clip's hash-grid table as f16, the fused motion-MLP weights
   (un-swizzled from tiny-cuda-nn's tensor-core layout into ordinary matrices) and the decode MLPs
   (transposed for coalesced GPU reads). The reference anchors are written once to `base/`; `manifest.json`
   records every dimension the shaders need.

3. **Pack (`tools/make_web_demo.py`).** Keeps only the files the viewer fetches, optionally trims to the first
   N clips, and adds the title, frame count, total size (for the progress bar) and the data license.

4. **Stream.** The page checks for a hardware WebGPU adapter before downloading anything, reads
   `datasets.json` and the dataset's `manifest.json`, then downloads one clip at a time (~13 MB each); the shared
   base and decode MLPs are fetched only once.

5. **Decode on the GPU (`decoder.js`).** For every frame of a clip, WGSL compute shaders evaluate, per anchor:
   hash-grid lookup at (position, time) → motion MLP → motion feature; concatenated with the static feature it
   goes through the four decode MLPs, which output `n_offsets` Gaussians per anchor (offset, scale, rotation,
   colour, opacity). Transparent Gaussians are dropped and the rest are compacted and packed to f16 in a
   per-frame GPU buffer. Decoding does not depend on the camera, so each frame is decoded once; the clip's
   network weights are then freed.

6. **Render (`renderer.js`).** Every screen refresh, the current frame's Gaussians are depth-sorted on the GPU
   (counting sort) and drawn as screen-space ellipses (EWA projection of each 3D Gaussian), blended back to front.

7. **Play (`gs-rt.js`).** Playback starts after the first decoded frame while later clips keep streaming.
   At clip boundaries two frames are rendered and cross-faded to hide the switch between clips' Gaussian sets.

---

## Core idea: GOP-style compression

The dynamic (4D) Gaussian field is cut into **clips (GOPs, `clip_size` frames each)**, encoded like a video codec:

| | Analogy | Stores |
|---|---|---|
| **reference clip** (first of each range) | video I-frame | **full** anchors (frozen, the base for every source clip) + its own dynamic field |
| **source clips** (the rest) | video P-frame | only the **residual anchors** relative to the reference + its own dynamic field |

Adjacent frames barely change, so storing only residuals keeps files small — this is what makes streaming feasible.

---

## Data layout

```
data/<name>/
  manifest.json          # index + architecture params (see below)
  base/                  # reference anchors, shared across all clips (stored once)
    anchor.f32  feat.f16  scaling.f16
  clip000/ clip001/ ...  # per clip
    anchor.f32 feat.f16 scaling.f16   # residual (anchors beyond the base)
    hashgrid.f16  fused.bin           # this clip's dynamic field (4D hash + fused MLP)
  decode_mlps.bin        # the 4 shared decode-MLP weights
  LICENSE                # data license
```

### What `manifest.json` is

The viewer's **single index + architecture spec**. The browser reads *only this* (never a Python config). It contains:
- `version` — export timestamp, used for cache-busting
- `clip_size`, `n_offsets`
- `base` — `{dir, n_anchors}`, the shared reference info
- `decode_dims` / `fused_dims` — the input/output dims of each MLP (used to configure the WGSL kernels)
- `clips[]` — for each clip `{id, n_anchors, dir, hashgrid dims, files}`
- optional: `title`, `frames`, `fps` (default playback rate), `total_bytes` (for the progress bar), `license`, `audio`

In other words: *what clips exist, where they are, and how to decode them* all live in the manifest, so selecting a dataset only needs one fetch.

---

## Runtime pipeline (`gs-rt.js`)

1. **List datasets** — read `datasets.json` (plus, on a local dev server, any extra folders in the `./data/` directory listing).
2. **Load `manifest.json`** → know every clip and the architecture.
3. **Create one shared WebGPU device** (key: not one per clip).
4. **Stream + decode per clip** — download a clip, decode every frame of it into a **GPU buffer**, then `destroy` that clip's params (keep only the frame buffers). Bounded by a VRAM budget.
5. **Playback starts after the first decoded frame** — each decoded frame is sorted + splatted in real time while later clips keep streaming in.

### Decode (`decoder.js`, WGSL compute)

```
pass1  hashgrid(anchor xyz, time t) → g[64]      # query the 4D spacetime hash grid
       fused MLP(g)                 → dy[64]      # dynamic feature delta
       feat = cat(static_feat[64], dy[64]) = 128
        ├ opacity MLP 128→256→n_offsets  + Sigmoid
        ├ color   MLP 128→256→3K         + Sigmoid
        ├ cov     MLP 128→256→7K
        └ offset  MLP 128→512→3K
assemble: xyz = anchor + offset·scaling;  rot = normalize(quat);  keep opacity > 0
```

Decode is **view-independent** → each frame is decoded once into a buffer, then reused for playback.

### Render (`renderer.js`, EWA splatting)

```
Σ_world = R·diag(s²)·Rᵀ
Σ_cam   = Rv·Σ_world·Rvᵀ
Σ_2d    = J·Σ_cam·Jᵀ         # J = projection Jacobian
→ eigen-decompose Σ_2d → major/minor axes → oriented quad
→ GPU counting sort by depth (65536 bins: histogram → prefix-sum → scatter) for back-to-front
→ fragment: α = opacity·exp(-0.5·r²);  premultiplied blending
```

---

## Why it's fast (optimizations)

1. **All-GPU, zero readback** — decode + sort + raster all stay on the GPU; `decodeToGPU` returns buffers, never reads back to the CPU.
2. **Fused MLP kernel** — one WGSL kernel keeps each layer's activations in **registers** (one thread per anchor), vs a general engine (onnxruntime) that materializes every `[N,H]` intermediate in VRAM and shuffles it (memory-bound). **Decode: 315 s (onnx WebGPU) → ~50 ms (fused GPU).**
3. **B=4 workgroup coarsening** — one workgroup (128 threads) handles 4 anchors; weights are read from L2 **once** and shared across the 4 → amortizes weight bandwidth (73 ms → ~50 ms).
4. **f16 assets** — hashgrid / feat / scaling stored as f16 → half the download and half the VRAM.
5. **Base sharing** — reference anchors are identical across clips → stored once in `base/`; source clips store only residuals.
6. **View-independent pre-decode** — decode doesn't depend on the camera → pre-decode all frames into GPU buffers once; playback just re-renders → real-time **> 24 fps**.
7. **Transposed / coalesced weights** — decode-MLP weights are transposed for coalesced GPU access.
8. **Cache-busting** — `manifest.version` → `?v=` on every asset URL → a re-deploy is always fresh, never a stale cache.
9. **Graceful OOM** — VRAM budget + `pushErrorScope('out-of-memory')` → multi-clip out-of-memory stops pre-decoding gracefully instead of crashing.
10. **Percentile framing** — the initial camera is framed from the 1–99th percentile of anchor bounds → ignores outlier Gaussians for stable auto-framing.
11. **Shared-file memoization** — `base/` and `decode_mlps.bin` are downloaded once and reused by every clip.

---

## Viewer features

- Plays the default dataset on open; dataset picker, frame-range selection (empty = all clips), fps control
- Play / pause / restart, timeline seek (in frame units)
- Left-drag orbit, right-drag / shift-drag pan, wheel / pinch zoom, space = play/pause
- The current view is kept in the URL (`#cam=az,el,radius,cx,cy,cz`) so a view can be shared
- **Cross-clip crossfade** — at clip boundaries both clips render fully to offscreen textures and blend linearly in image space over a small window (`?fade=N`, default 1 frame each side), hiding the Gaussian-set switch without luminance dips (`0` disables; larger N = softer but ghosts fast motion)
- Optional synced audio (`manifest.audio`)
- GPU check before any download: clear messages when WebGPU is missing, the GPU is blocklisted, or Chrome fell back to software SwiftShader

---

## Producing data (export)

Datasets come from the ClipGStream training code plus an exporter (steps 1–2 above). Exporting needs the trained
model, PyTorch, tiny-cuda-nn and a CUDA GPU, so it is not part of this repository. Any folder that follows the
[data layout](#data-layout) plays in this viewer; `tools/make_web_demo.py` turns an export into a publishable
dataset and prints its `datasets.json` entry.

## Repository layout

| Branch | Contents |
|---|---|
| `main` | the viewer (`index.html`, `gs-rt.js`, `decoder.js`, `renderer.js`, `datasets.json`), `tools/make_web_demo.py` and the Pages workflow |
| `demo-data` | the demo dataset (`KF_demo/`), deployed to `data/` on GitHub Pages |

Deploying: push `main` first (the first branch pushed to an empty repository becomes its default branch, and only
the default branch may deploy to Pages), then `demo-data`. Set *Settings → Pages → Source* to **GitHub Actions**
(not "Deploy from a branch") and run the workflow, which checks out both branches. After updating the data,
re-run the *Deploy to GitHub Pages* workflow from the Actions tab. Replace the `demo-data` commit
(amend + force-push) instead of stacking new ones, so the repository does not grow with old copies.

## License

- **Viewer code:** [Apache License 2.0](LICENSE).
- **Demo data** (`demo-data` branch, `data/KF_demo/`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — non-commercial use only, with attribution.

This viewer is an independent implementation for playing ClipGStream reconstructions; it is not affiliated with
the ClipGStream authors. If you use the method, please cite the paper:

```bibtex
@misc{liang2026clipgstreamclipstreamgaussiansplatting,
      title={ClipGStream: Clip-Stream Gaussian Splatting for Any Length and Any Motion Multi-View Dynamic Scene Reconstruction},
      author={Jie Liang and Jiahao Wu and Chao Wang and Jiayu Yang and Xiaoyun Zheng and Kaiqiang Xiong and Zhanke Wang and Jinbo Yan and Feng Gao and Ronggang Wang},
      year={2026},
      eprint={2604.13746},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2604.13746},
}
```

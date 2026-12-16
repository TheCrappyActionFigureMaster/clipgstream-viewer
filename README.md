# ClipGStream WebGPU Viewer

A zero-dependency, real-time web player for dynamic 4D Gaussian Splatting reconstructions from
[ClipGStream](https://github.com/liangjie1999/ClipGStream) (CVPR 2026). No WASM, no third-party libraries.

<p align="center">
  <a href="https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/">
    <img src="assets/preview.webp" width="800" alt="KF (Kung Fu) demo: 60 frames rendered by this viewer">
  </a>
</p>

**▶ Live demo** — 170-frame Kung Fu sequence, in two versions:

| | [WebGL2](https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/) (default) | [WebGPU](https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/?data=./data/KF_demo) |
|---|---|---|
| Data | pre-decoded Gaussians | native ClipGStream model |
| Neural decoding | done offline | live, on the GPU |
| Depth sorting | CPU (Web Worker) | GPU |
| Download | 137 MB | 262 MB |
| GPU memory | ~0.14 GB | ~5 GB |

The [Pipeline](#pipeline) below describes the WebGPU version; the WebGL2 version is [a separate section](#webgl2-version-pre-decoded).

---

## Turning on WebGPU

Only the WebGPU version needs this.

<details open>
<summary><b>Windows</b> — Chrome / Edge 113+</summary>

1. Update the graphics driver.
2. Turn on *Settings → System → Use graphics acceleration when available*.
3. Laptops with two GPUs: set the browser to *High performance* in Windows *Settings → System → Display → Graphics*.
4. Still failing: enable `chrome://flags/#ignore-gpu-blocklist` (Edge: `edge://flags`) and restart.

</details>

<details open>
<summary><b>macOS</b> — Chrome / Edge 113+, Safari 26+</summary>

- On by default. Older Safari: *Develop → Feature Flags → WebGPU* (Develop menu: *Settings → Advanced*).

</details>

<details open>
<summary><b>Linux</b> — Chrome</summary>

- Chrome often blocklists the GPU and falls back to software WebGPU (SwiftShader). Quit Chrome and start it with:

  ```bash
  google-chrome --ignore-gpu-blocklist --enable-features=Vulkan
  ```

- NVIDIA: use the proprietary driver.

</details>

---

## Pipeline

### 1. Trained model (ClipGStream)

- **Clips** — 10 frames each; the demo has 17 clips (170 frames).
- **Reference clip** — the full anchor set (149,679), reused by every later clip.
- **Source clips** — only their residual anchors (≤ ~42k) plus their own motion field.
- **Anchor** — position, 64-dim static feature, 6 scaling values; spawns 5 Gaussians.
- **Motion field** (per clip) — 4D hash grid over (x, y, z, t), 16 levels × 4 features → fused MLP 64 → 128 → 64 (ReLU, no bias) → 64-dim dynamic feature.
- **Decode MLPs** (shared) — input `[static 64 | dynamic 64]`:

  | MLP | Layers | Output (per Gaussian) |
  |---|---|---|
  | opacity | 128 → 256 → 5, sigmoid | opacity |
  | color | 128 → 256 → 15, sigmoid | RGB |
  | cov | 128 → 256 → 35 | 3 scale + 4 quaternion |
  | offset | 128 → 512 → 15 | xyz offset from the anchor |

### 2. Export (offline, CUDA; not in this repo)

- **Hash grid** — f16, 2¹⁶ × 4 × 16 levels, 8 MB per clip.
- **Fused MLP** — split from tiny-cuda-nn's parameter buffer (network first, then hash table) and un-swizzled from its 16×16 tensor-core layout; matches tiny-cuda-nn (cosine 1.0).
- **Decode MLPs** — stored transposed for coalesced GPU reads.
- **Anchors** — positions f32; features and scaling f16.
- **Base sharing** — reference anchors written once to `base/`; clips hold only residuals.
- **`manifest.json`** — clips, files, hash-grid levels and bounds, MLP sizes; the decode shader is generated from it.

### 3. Packaging (`tools/make_web_demo.py`)

- Keeps only the files the viewer fetches; optional first-N-clips trim.
- Adds title, frames, fps, total size and license to the manifest; checks GitHub's 100 MB file limit.
- Demo: 88 files, 262 MB (~15 MB per clip).

### 4. Startup and streaming (`gs-rt.js`)

- **GPU check** before any download; no adapter or SwiftShader → per-OS instructions.
- **One WebGPU device** shared by decoder and renderer; decoded frames stay on the GPU.
- **Clip-by-clip download**; base and decode MLPs fetched once.
- **Early start** — plays after the first decoded frame while the rest streams in.

### 5. Decoding (`decoder.js`, WGSL compute)

- **Pass 1 — hash grid** (thread per anchor): normalised position + time in clip → 16 corners per level (level 0 dense, others hashed) → quadrilinear blend → 64-dim encoding.
- **Pass 2 — MLPs** (128-thread workgroup per 4 anchors, weights shared, activations in shared memory):
  - fused MLP → dynamic feature → concat static → 4 decode MLPs;
  - position = anchor + offset × scaling; size = base × sigmoid; rotation = normalised quaternion; colour → SH DC;
  - drop opacity ≤ 0.05; compact survivors with an atomic counter.
- **Pass 3 — pack** to f16 (36 B per Gaussian instead of 68).
- **Cost** — ~5–6 ms and ~850k Gaussians per frame on an RTX 5090; ~5 GB for the full demo.
- **Decode once** — camera-independent; each clip's weights are freed after its 10 frames.

### 6. Rendering (`renderer.js`)

- **Cull** — Gaussians outside near/far or off-screen are skipped.
- **Sort** — depth quantised into 65,536 bins; GPU counting sort with a parallel prefix sum, back to front.
- **Project** — EWA: Σ = R·diag(s²)·Rᵀ → camera space → Jacobian → 2D covariance (+0.3 px² anti-aliasing).
- **Draw** — one instanced quad per Gaussian; α = opacity · exp(−½ r²); premultiplied blending.

### 7. Playback

- Plays from the decoded GPU buffers at the chosen fps; seekable.
- **Crossfade** at clip boundaries in image space (`?fade=N`, default 1).
- **Redraw** only when the frame or the view changes.
- **Memory limit** — stops loading cleanly and loops what is loaded.

---

## WebGL2 version (pre-decoded)

Not the native ClipGStream format: the networks are evaluated offline and only the resulting Gaussians are shipped.

- **Baking** (offline, CUDA; not in this repo) — every frame is decoded, then each Gaussian is stored once for the whole sequence, once per clip, or per frame, depending on how visibly it changes. Nearly invisible Gaussians are dropped.
- **Record** — 16 bytes: position 3 × 16 bit (asinh-warped), scale 3 × 8, rotation 23, colour + opacity 4 × 8.
- **Quality** — 44.5 dB mean PSNR against the live decode (1,020 rendered images; minimum 36.0 dB).
- **Loading** (`baked.js`) — all records in one integer texture; a frame is three ranges of it, so it needs no memory of its own.
- **Sorting** (`sorter.js`) — counting sort in a Web Worker. The sorted lists of still Gaussians are reused until the camera moves; each frame sorts and merges only its moving part.
- **Drawing** (`renderer-gl.js`) — same projection, blending and crossfade as the WebGPU renderer.

---

## Data layout

**WebGPU version**

```
data/<name>/
  manifest.json          # index + architecture params
  base/                  # reference anchors, shared across all clips (stored once)
    anchor.f32  feat.f16  scaling.f16
  clip000/               # reference clip: its anchors are base/
    hashgrid.f16  fused.bin           # this clip's motion field (4D hash grid + fused MLP)
  clip001/ clip002/ ...  # source clips
    anchor.f32 feat.f16 scaling.f16   # residual anchors (beyond the base)
    hashgrid.f16  fused.bin           # this clip's motion field
  decode_mlps.bin        # the 4 shared decode-MLP weights
  LICENSE                # data license
```

`manifest.json` tells the viewer which clips exist, where they are and the network sizes.

**WebGL2 version**

```
data/<name>/
  manifest.json          # record counts, quantisation ranges
  global.bin             # Gaussians shared by all frames
  clip000.bin ...        # per clip: its still Gaussians, then the moving ones frame by frame
  LICENSE
```

---

## Run locally

```bash
git clone https://github.com/TheCrappyActionFigureMaster/clipgstream-viewer
cd clipgstream-viewer
git clone --depth 1 -b demo-data https://github.com/TheCrappyActionFigureMaster/clipgstream-viewer data
rm -rf data/.git
python -m http.server 8080     # any static file server works
# open http://localhost:8080/
```

Datasets are listed in `datasets.json` (`name`, `url`, `renderer`, `size_mb`, `fps`, `default`, `link`, `camera`); copy `camera` from the `#cam=` part of the URL after framing the scene.

---

## License

- **Viewer code:** [Apache License 2.0](LICENSE).
- **Demo data** (`demo-data` branch, `data/KF_demo/` and `data/KF_baked/`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Non-commercial use only, with attribution.

Independent viewer, not affiliated with the ClipGStream authors. If you use the method, please cite:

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

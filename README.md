# ClipGStream WebGPU Viewer

A zero-dependency, **all-WebGPU** real-time player for dynamic 4D Gaussian Splatting reconstructions from
[ClipGStream](https://github.com/liangjie1999/ClipGStream) (CVPR 2026). Neural decoding, depth sorting and
rasterization all run on the GPU — decoded Gaussians never leave it. No WASM, no third-party libraries.

<p align="center">
  <a href="https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/">
    <img src="assets/preview.webp" width="800" alt="KF (Kung Fu) demo: 60 frames rendered by this viewer">
  </a>
</p>

**▶ [Live demo](https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/)** — 170-frame Kung Fu sequence, 262 MB, starts playing after the first decoded frame.

---

## Requirements

| | |
|---|---|
| **Browser** | A desktop browser with WebGPU on a real GPU: Chrome / Edge 113+ on Windows, macOS or ChromeOS, or Safari 26+. On Linux, WebGPU usually has to be turned on with flags ([see below](#turning-on-webgpu)). Other browsers with WebGPU may work but are untested. |
| **GPU** | A discrete GPU is recommended. The full demo keeps about **5 GB** of decoded frames in GPU memory. |
| **Device** | Desktop or laptop. Phones and tablets are not supported. |

**GPU memory budget.** When the budget is reached, the viewer plays a shorter loop. Override it with `?budget=GB`.

| GPU | Default budget |
|---|---|
| Discrete, and all others | 8 GB |
| Apple Silicon | Half the system RAM, up to 4 GB |
| Intel (non-Arc) and mobile GPUs | 1.5 GB |

### Turning on WebGPU

The viewer checks for a hardware WebGPU adapter before downloading anything. If it finds none, it shows these steps.

<details open>
<summary><b>Windows</b></summary>

Chrome or Edge 113+ has WebGPU on by default.

1. Update the graphics driver.
2. Keep *Settings → System → Use graphics acceleration when available* on.
3. On laptops with two GPUs, set the browser to *High performance* in Windows *Settings → System → Display → Graphics*.
4. If it still fails, enable `chrome://flags/#ignore-gpu-blocklist` (Edge: `edge://flags`) and restart the browser.

</details>

<details open>
<summary><b>macOS</b></summary>

Chrome or Edge 113+, or Safari 26 and later, have WebGPU on by default.

In older Safari versions, enable *Develop → Feature Flags → WebGPU*. To show the Develop menu, turn it on in *Settings → Advanced*.

</details>

<details open>
<summary><b>Linux</b></summary>

Chrome often blocklists the GPU and silently falls back to a software WebGPU (SwiftShader), which is thousands of times slower. Quit Chrome completely and start it with:

```bash
google-chrome --ignore-gpu-blocklist --enable-features=Vulkan
```

On NVIDIA, use the proprietary driver. `chrome://gpu` should then report WebGPU as *Hardware accelerated*.

</details>

---

## Controls

| Input | Action |
|---|---|
| Left drag | Orbit |
| Right drag / Shift + drag | Pan |
| Wheel / trackpad pinch | Zoom |
| Space, ⏸ | Play / pause |
| Timeline | Seek |

The current view is kept in the URL (`#cam=…`), so you can share a link to a specific view.

### URL parameters

| Parameter | Example | Meaning |
|---|---|---|
| `data` | `data=<url>` | Dataset folder. Can be on another origin if it allows CORS. |
| `gframes` | `gframes=0-49,100-119` | Global frames to play |
| `fps` | `fps=24` | Playback rate |
| `budget` | `budget=8` | GB of GPU memory for decoded frames |
| `keep` | `keep=0.05` | Opacity threshold: fainter Gaussians are dropped (default `0.05`) |
| `fade` | `fade=1` | Cross-clip crossfade half-window, in frames (default `1`, `0` = off) |
| `#cam` | `#cam=az,el,radius,cx,cy,cz` | Initial view |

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

Datasets are listed in `datasets.json`. With `python -m http.server`, any extra folder under `data/` is listed too. Each entry has these fields:

```text
{"name", "url", "size_mb", "fps", "default", "camera": [az, el, radius, cx, cy, cz]}
```

| Field | Meaning |
|---|---|
| `size_mb` | Size shown in the picker |
| `fps` | Default playback rate |
| `camera` | Initial view. Frame the scene, then copy the `#cam=` part of the URL. |

---

## Pipeline: from a trained model to WebGPU playback

Each stage below lists what it does and how the data is prepared for the browser.

### 1. Trained model (ClipGStream)

- **Clips.** The sequence is split into clips of `clip_size` frames (10 in the demo, 17 clips = 170 frames).
- **Reference clip.** Learns the full set of **anchors** (149,679 in the demo). Every later clip reuses them.
- **Source clips.** Store only the **residual anchors** they add (up to ~42k per clip in the demo) and their own motion field.
- **Per anchor:**
  - position (3 floats);
  - static feature (64 floats);
  - scaling (6 floats: 3 for the offsets, 3 for the Gaussian sizes);
  - spawns `n_offsets` Gaussians (5 in the demo).
- **Motion field (one per clip):**
  - 4D multiresolution hash grid over (x, y, z, t), in the style of instant-ngp;
  - 16 levels × 4 features → 64-dim encoding;
  - followed by a small "fused" MLP, 64 → 128 → 64 with ReLU and no bias;
  - output: a 64-dim **dynamic feature**, i.e. how this anchor looks and moves at time t.
- **Decode MLPs (four, shared by all clips).** Input is the 128-dim feature `[static 64 | dynamic 64]`:
  | MLP | Layers | Output per anchor |
  |---|---|---|
  | opacity | 128 → 256 → 5, sigmoid | one opacity per Gaussian |
  | color | 128 → 256 → 15, sigmoid | RGB per Gaussian |
  | cov | 128 → 256 → 35 | 3 scale + 4 rotation (quaternion) per Gaussian |
  | offset | 128 → 512 → 15 | xyz offset from the anchor per Gaussian |

### 2. Export: PyTorch / tiny-cuda-nn → plain GPU buffers

- Done once, offline, by an exporter in the training code (needs CUDA; not part of this repo).
- **Hash grid table:**
  - written as f16;
  - 2¹⁶ entries × 4 features × 16 levels = 4,194,304 values, **8 MB per clip**.
- **Fused MLP weights:**
  - tiny-cuda-nn stores the network parameters first and the hash table after them in one buffer, so the two are split there;
  - its weights use a 16×16 tensor-core tile layout, so each layer is **un-swizzled** into an ordinary matrix;
  - checked against tiny-cuda-nn: cosine similarity 1.0.
- **Decode MLP weights:**
  - stored **transposed** (`[in, hidden]`, `[hidden, out]`);
  - neighbouring GPU threads then read neighbouring memory (coalesced reads).
- **Anchors:** positions as f32; static features and scaling as f16 (half the download and the GPU memory).
- **Base sharing:** the reference anchors are written once to `base/`; each clip folder holds only its residual anchors.
- **`manifest.json`:** records the clips, file names, hash-grid levels and bounds, and MLP sizes. The decode-MLP shader is generated from these numbers.

### 3. Packaging (`tools/make_web_demo.py`)

- Copies only the files the viewer fetches, and can trim to the first N clips.
- Adds `title`, `frames`, `fps`, `total_bytes` (for the progress bar) and the data license to the manifest.
- Checks that every file is below GitHub's 100 MB limit, and prints the `datasets.json` entry.
- Demo result: 88 files, 262 MB, about 15 MB per clip.

### 4. Startup and streaming (`gs-rt.js`)

- **GPU check first.** Asks for a WebGPU adapter before any download. If there is none, or it is the software SwiftShader adapter, the page shows the per-OS instructions above and stops.
- **Dataset.** Reads `datasets.json` (default dataset, initial camera) and then the dataset's `manifest.json`.
- **One GPU device.** A single WebGPU device is shared by the decoder and the renderer, so decoded frames never leave the GPU.
- **Clip by clip.** Downloads one clip at a time. The base and decode MLPs are downloaded once and reused for every clip.
- **Early start.** Playback begins after the first frame is decoded; the remaining clips stream in the background.

### 5. Neural decoding on the GPU (`decoder.js`, WGSL compute)

The decoder runs the whole network for every frame; only a 4-byte survivor count is read back to the CPU.

- **Pass 1: hash grid, one thread per anchor.**
  - Position is normalised to the scene bounding box; time `t` is the frame's position inside its clip.
  - For each of the 16 levels:
    - finds the 16 surrounding grid corners in 4D;
    - looks them up: level 0 directly, finer levels through a spatial hash (coordinates × primes, XOR, mod 2¹⁶);
    - blends them with quadrilinear weights.
  - Result: a 64-dim encoding per anchor.
- **Pass 2: MLPs and assembly, one 128-thread workgroup per 4 anchors.**
  - **Weight sharing:** each weight is read once from memory and used for all 4 anchors.
  - **On-chip activations:** hidden activations stay in workgroup shared memory.
  - **Order:**
    - fused MLP → 64-dim dynamic feature;
    - concatenated with the static feature;
    - the 4 decode MLPs;
    - assemble each Gaussian:
      - position = anchor + offset × anchor scaling;
      - size = base scale × sigmoid(output);
      - rotation = normalised quaternion;
      - colour → spherical-harmonics DC term.
  - **Culling:** Gaussians with opacity ≤ `keep` (0.05) are dropped.
  - **Compaction:** survivors are appended with an atomic counter, so the output is dense.
- **Pass 3: pack.** Each Gaussian is packed to f16, 36 bytes instead of 68.
- **Cost.** Measured on an RTX 5090: about **5–6 ms** per frame, ~850k Gaussians per frame. The full demo keeps ~5 GB of decoded frames on the GPU.
- **Decode once.** The output does not depend on the camera, so each frame is decoded only once. The clip's weights are freed after its 10 frames are decoded.

### 6. Rendering (`renderer.js`)

Runs every screen refresh.

- **Depth sort:**
  - each Gaussian's view depth is quantised into 65,536 bins;
  - a GPU counting sort (histogram → prefix sum → scatter) orders them back to front.
- **Projection (EWA splatting):**
  - 3D covariance Σ = R·diag(s²)·Rᵀ;
  - into camera space, then onto the screen with the projection Jacobian J → 2D covariance;
  - a 0.3 px² dilation is added, which avoids sub-pixel aliasing.
- **Drawing:**
  - each Gaussian is drawn as one instanced quad along the eigenvectors of its 2D covariance;
  - the fragment shader computes α = opacity · exp(−½ r²);
  - premultiplied colours are blended back to front.

### 7. Playback

- Frames advance at the chosen fps from the decoded GPU buffers; the timeline seeks to any decoded frame.
- **Cross-clip crossfade.** At a clip boundary the clip's Gaussian set changes. To hide the jump, two frames are rendered to offscreen textures and mixed linearly in image space (`?fade=N`, default 1 frame on each side).
- **Memory limit.** If decoded frames reach the GPU memory budget, or the GPU runs out of memory, loading stops cleanly and the loaded part loops.

---

## Data layout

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

`manifest.json` is the only file the browser reads to understand a dataset: which clips exist, where they are, and the network dimensions needed to decode them.

---

## License

- **Viewer code:** [Apache License 2.0](LICENSE).
- **Demo data** (`demo-data` branch, `data/KF_demo/`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Non-commercial use only, with attribution.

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

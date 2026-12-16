# ClipGStream WebGPU Viewer

A zero-dependency, **all-WebGPU** real-time player for dynamic 4D Gaussian Splatting scenes from [ClipGStream](https://github.com/liangjie1999/ClipGStream) (CVPR 2026).

### ▶ [Open the live demo](https://thecrappyactionfiguremaster.github.io/clipgstream-viewer/)

The demo streams a 170-frame Kung Fu sequence (262 MB). It starts playing as soon as the first frame is decoded, while the rest keeps downloading.

Decoding (4D hash grid + MLPs), depth sorting and rasterization all run on the GPU. There is no CPU readback, no WASM and no third-party library.

---

## What you're looking at

**Gaussian Splatting.** The scene is made of a large number of small, soft, coloured 3D blobs called *Gaussians*. Each one has a position, a size, an orientation, a colour and an opacity. To draw a frame, the blobs are sorted by depth and blended onto the screen from back to front. The result looks like a photo, and you can view it from any angle.

**4D (dynamic).** A static scene has one set of Gaussians. A *dynamic* scene, here a person doing Kung Fu, needs a different set for every moment. Time is the fourth dimension.

**Clips, like video compression.** Storing a full set of Gaussians for every frame would be far too large to stream. ClipGStream borrows the *group of pictures* (GOP) idea from video codecs: the sequence is cut into short **clips** of `clip_size` frames (10 in the demo).

| | Video analogy | What it stores |
|---|---|---|
| **Reference clip** | Key frame (I-frame) | The **full** set of *anchors*, reused by every later clip, plus its own motion field |
| **Source clips** | Difference frames (P-frames) | Only the **residual** anchors it adds on top of the reference, plus its own motion field |

Neighbouring frames barely change, so storing only the differences keeps each clip to about **15 MB**. That is what makes streaming possible.

**Anchors → Gaussians, on your GPU.** The files don't contain Gaussians. They contain **anchors** (3D points, each with a learned feature vector) and small neural networks:

- a **motion field** (a 4D hash grid over x, y, z, t, followed by a tiny MLP) tells each anchor how it changes at a given time;
- four shared **decode MLPs** turn each anchor into a handful of Gaussians.

The browser runs these networks on the GPU, once per frame, and then renders the resulting Gaussians in real time.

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
| Discrete | 8 GB |
| Apple Silicon | Half the system RAM, up to 4 GB |
| Other integrated | 1.5 GB |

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

## How it works

```mermaid
flowchart LR
    subgraph Offline
      A["1 · Train"] --> B["2 · Export"] --> C["3 · Pack"]
    end
    subgraph "In the browser (WebGPU)"
      D["4 · Stream"] --> E["5 · Decode"] --> F["6 · Render"] --> G["7 · Play"]
    end
    C --> D
```

1. **Train** (ClipGStream, CUDA). Multi-view video is cut into clips of `clip_size` frames (10 here). The reference clip learns the full set of anchors. Each source clip adds only the anchors it needs and learns its own motion field. Four shared decode MLPs turn anchor features into Gaussians.

2. **Export** (exporter in the training repo, not part of this repo). The PyTorch / tiny-cuda-nn model becomes plain binary arrays the browser can upload to the GPU:
   - anchors as f32; static features, scales and each clip's hash-grid table as f16;
   - the fused motion-MLP weights, un-swizzled from tiny-cuda-nn's tensor-core layout into ordinary matrices;
   - the decode MLPs, transposed for coalesced GPU reads.

   The reference anchors are written once to `base/`. `manifest.json` records every dimension the shaders need.

3. **Pack** (`tools/make_web_demo.py`). Keeps only the files the viewer fetches and can trim to the first N clips. Adds the title, frame count, total size (for the progress bar) and the data license.

4. **Stream.** After the GPU check, the page reads `datasets.json` and the dataset's `manifest.json`, then downloads one clip at a time (~15 MB each). The shared base and decode MLPs are fetched only once.

5. **Decode** (`decoder.js`, WGSL compute). For every frame of a clip, each anchor goes through:
   - a hash-grid lookup at (position, time), then the motion MLP, giving a motion feature;
   - joined with the static feature, the four decode MLPs, which output `n_offsets` Gaussians per anchor (offset, scale, rotation, colour, opacity).

   Transparent Gaussians are dropped. The rest are compacted and packed to f16 in a per-frame GPU buffer. Decoding does not depend on the camera, so each frame is decoded only once. The clip's network weights are then freed.

6. **Render** (`renderer.js`). On every screen refresh, the current frame's Gaussians are depth-sorted on the GPU (counting sort), drawn as screen-space ellipses (EWA projection of each 3D Gaussian) and blended back to front.

7. **Play** (`gs-rt.js`). Playback starts after the first decoded frame while later clips keep streaming. At clip boundaries, two frames are rendered and cross-faded to hide the switch between the clips' Gaussian sets.

---

## Data layout

```
data/<name>/
  manifest.json          # index + architecture params
  base/                  # reference anchors, shared across all clips (stored once)
    anchor.f32  feat.f16  scaling.f16
  clip000/ clip001/ ...  # per clip
    anchor.f32 feat.f16 scaling.f16   # residual (anchors beyond the base)
    hashgrid.f16  fused.bin           # this clip's dynamic field (4D hash + fused MLP)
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

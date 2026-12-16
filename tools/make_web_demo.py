#!/usr/bin/env python
# make_web_demo.py — turn an exporter output folder into a publishable dataset for the viewer.
#
#   1. keeps only the files the viewer fetches (bases, decode MLPs, the files listed per clip);
#      drops leftovers such as onnx/
#   2. optionally keeps only the first N clips (--clips)
#   3. cleans manifest.json (drops onnx / decode_note / mode) and adds title, version, frames, fps,
#      total_bytes (progress bar) and license
#   4. writes a LICENSE file (CC BY-NC 4.0)
#   5. prints a datasets.json entry
#
# Usage:
#   python tools/make_web_demo.py <exported_dataset_dir> <out_dir> [--clips N] [--title "..."] [--fps 24]
import os
import sys
import json
import time
import shutil
import argparse

DROP_KEYS = ("onnx", "decode_note", "mode")
MAX_FILE = 100 * 1000 * 1000   # GitHub hard per-file limit

DATA_LICENSE = """\
{title} — ClipGStream demo data

Copyright (c) {year} TheCrappyActionFigureMaster

This dataset (all files in this directory) is licensed under the
Creative Commons Attribution-NonCommercial 4.0 International License
(CC BY-NC 4.0). To view a copy of this license, visit
https://creativecommons.org/licenses/by-nc/4.0/

You may share and adapt the data for non-commercial purposes, provided you
give appropriate credit. Commercial use is not permitted.
"""


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    size = os.path.getsize(dst)
    if size > MAX_FILE:
        sys.exit(f"error: {dst} is {size} bytes, above the 100 MB GitHub per-file limit")
    return size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--clips", type=int, default=0, help="keep only the first N clips (0 = all)")
    ap.add_argument("--title", default="")
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--url", default="", help="url for the datasets.json entry (default ./data/<out folder name>)")
    a = ap.parse_args()

    m = json.load(open(os.path.join(a.src, "manifest.json"), encoding="utf-8"))
    clips = sorted(m["clips"], key=lambda c: c["id"])
    if a.clips:
        clips = clips[: a.clips]
    if os.path.exists(a.out):
        sys.exit(f"error: {a.out} already exists")

    total = 0
    nfiles = 0
    # shared bases (single segment: manifest.base; merged segments: manifest.bases[clip.base])
    bases = {}
    if m.get("base"):
        bases[m["base"]["dir"]] = True
    for c in clips:
        if c.get("base") and m.get("bases"):
            bases[m["bases"][c["base"]]["dir"]] = True
    for bdir in bases:
        for f in ("anchor.f32", "feat.f16", "scaling.f16"):
            total += copy(os.path.join(a.src, bdir, f), os.path.join(a.out, bdir, f))
            nfiles += 1
    # decode MLPs (one per segment in merged datasets, named by clip.mlps)
    for mlps in sorted({c.get("mlps", "decode_mlps.bin") for c in clips}):
        total += copy(os.path.join(a.src, mlps), os.path.join(a.out, mlps))
        nfiles += 1
    # per-clip files: only those listed in clip.files (a reference clip has no residual files)
    for c in clips:
        files = c.get("files") or {}
        for f in files.values():
            total += copy(os.path.join(a.src, c["dir"], f), os.path.join(a.out, c["dir"], f))
            nfiles += 1

    # manifest
    if m.get("bases"):   # keep only the bases in use
        used = {c.get("base") for c in clips}
        m["bases"] = {k: v for k, v in m["bases"].items() if k in used}
    for k in DROP_KEYS:
        m.pop(k, None)
    m["clips"] = clips
    title = a.title or os.path.basename(os.path.normpath(a.out))
    m["title"] = title
    m["version"] = time.strftime("%Y%m%d%H%M%S")
    m["frames"] = len(clips) * m["clip_size"]
    m["fps"] = a.fps
    m["license"] = "CC BY-NC 4.0"
    m["total_bytes"] = total   # excludes manifest.json itself
    mj = json.dumps(m, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as fh:
        fh.write(mj)
    with open(os.path.join(a.out, "LICENSE"), "w", encoding="utf-8") as fh:
        fh.write(DATA_LICENSE.format(title=title, year=time.strftime("%Y")))

    name = os.path.basename(os.path.normpath(a.out))
    entry = {
        "name": title,
        "url": a.url or f"./data/{name}",
        "size_mb": round(total / 1e6),
        "frames": m["frames"],
        "fps": a.fps,
        "default": True,
    }
    print(f"done: {len(clips)} clips / {m['frames']} frames / {nfiles} files / {total} bytes ({total / 1e6:.1f} MB) -> {a.out}")
    print("datasets.json entry:")
    print(json.dumps(entry, ensure_ascii=False))


if __name__ == "__main__":
    main()

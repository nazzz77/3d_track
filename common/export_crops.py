"""Export full-resolution box crops for the bounding-box tracking modes.

For each clip in BOXES (common/track3d_data.py), decode raw_data/<clip>.zip at the recorded
1920x1440 resolution, cut the box without resampling and store the frames of clip.npz (same
original Stray frame numbers) as JPEG bytes in preprocessed_data/<clip>/crop.npz:
  jpeg_bytes, jpeg_offsets  one JPEG per frame, at the same quality as clip.npz
  frame_idx                 original Stray frame numbers, equal to clip.npz's
  box                       x0, y0, x1, y1 in pixels of orig_size
  orig_size, jpeg_quality
load_clip(..., crop=True) in common/track3d_data.py reads it. Runs on macOS only, like
preprocess_stray.py, whose frame decoder (stray_decode.swift) it uses with a crop rectangle.

Usage (from the track3d folder, after preprocess_stray.py):
  python3 common/export_crops.py                  # every clip in BOXES
  python3 common/export_crops.py --clips pen      # selected clips
  python3 common/export_crops.py --overwrite      # redo existing crops
"""
import argparse
import glob
import io
import os
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from preprocess_stray import JPEG_QUALITY, ROOT, build_decoder  # noqa: E402
from track3d_data import BOXES  # noqa: E402


def export_crop(clip, zip_path, clip_dir, decoder, tmp_root):
    box = BOXES[clip]
    x0, y0, x1, y1 = box
    with np.load(os.path.join(clip_dir, "clip.npz")) as data:
        frame_idx = data["frame_idx"]
        orig_size = tuple(int(v) for v in data["orig_size"])
    if not (0 <= x0 < x1 <= orig_size[0] and 0 <= y0 < y1 <= orig_size[1]):
        raise ValueError(f"{clip}: box {box} is outside the {orig_size} frame")
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        raw = os.path.join(tmp, "raw")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(raw)
        rgbs = glob.glob(os.path.join(raw, "**", "rgb.mp4"), recursive=True)
        if len(rgbs) != 1:
            raise RuntimeError(f"{zip_path}: expected one rgb.mp4, found {len(rgbs)}")
        fdir = os.path.join(tmp, "frames")
        w, h = x1 - x0, y1 - y0
        subprocess.run([decoder, rgbs[0], fdir, str(w), str(h), str(JPEG_QUALITY),
                        str(x0), str(y0), str(w), str(h)], check=True)
        source = tuple(int(v) for v in open(os.path.join(fdir, "source_size.txt")).read().split())
        if source != orig_size:
            raise RuntimeError(f"{clip}: video is {source}, clip.npz says {orig_size}")
        # As in preprocess_stray.py, decoded frame k is original Stray frame k.
        jpegs = [open(os.path.join(fdir, f"{i:06d}.jpg"), "rb").read() for i in frame_idx]
    with Image.open(io.BytesIO(jpegs[0])) as first:
        if first.size != (w, h):
            raise RuntimeError(f"{clip}: crop frames are {first.size}, expected {(w, h)}")
    offsets = np.zeros(len(jpegs) + 1, np.int64)
    offsets[1:] = np.cumsum([len(b) for b in jpegs])
    np.savez(os.path.join(clip_dir, "crop.npz"), jpeg_bytes=np.frombuffer(b"".join(jpegs), np.uint8),
             jpeg_offsets=offsets, frame_idx=frame_idx, box=np.array(box), orig_size=np.array(orig_size),
             jpeg_quality=np.float32(JPEG_QUALITY))
    return len(jpegs), (w, h), offsets[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default=os.path.join(ROOT, "raw_data"))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "preprocessed_data"))
    p.add_argument("--clips", nargs="*", default=sorted(BOXES), help="clips with a box in BOXES")
    p.add_argument("--decoder", help="prebuilt stray_decode binary; compiled automatically if omitted")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    unknown = [c for c in args.clips if c not in BOXES]
    if unknown:
        p.error(f"no box defined for {unknown}; edit BOXES in common/track3d_data.py")
    with tempfile.TemporaryDirectory() as tmp_root:
        decoder = args.decoder or build_decoder(tmp_root)
        for clip in args.clips:
            clip_dir = os.path.join(args.data_dir, clip)
            if os.path.exists(os.path.join(clip_dir, "crop.npz")) and not args.overwrite:
                print(f"{clip}: crop.npz exists, skipped (use --overwrite)")
                continue
            n, size, nbytes = export_crop(clip, os.path.join(args.raw_dir, f"{clip}.zip"), clip_dir,
                                          decoder, tmp_root)
            print(f"{clip}: {n} frames, box {BOXES[clip]} ({size[0]}x{size[1]}), {nbytes / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

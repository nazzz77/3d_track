"""Run DELTA (sparse 3D tracking) on every preprocessed clip and setting.

Works on a Runpod pod or on UMD's Zaratan cluster (see run_delta.sbatch); prepare the machine once
with setup_env.sh. Clips are read with common/track3d_data.py, so DELTA sees the same frames as every
other method, and it tracks the same query points as the SpatialTrackerV2 runs.

Results go to results/<clip>/<mode>/ next to this script, in the same format as spatracker_v2, so
viewer/track3d_viewer.py shows them next to the other methods:
  tracks.npz     2D tracks, 3D tracks in camera and world frames, visibility
  result.npz     input depth, intrinsics, camera poses and frames (for the viewer's point cloud)
  overlay.mp4    2D tracks drawn on the video
  log.json       settings, runtime, GPU memory and errors, plus stages, events, environment, what the
                 model received (model_input) and track statistics (common/run_log.py); rewritten
                 after every stage with status "running", so a killed run still leaves its log
  gpu_trace.csv  GPU memory and utilisation sampled with nvidia-smi during the run
results/summary.json lists every run (merged with the runs of earlier invocations). Finished runs
are skipped, so the job can be resubmitted.

Settings (--modes):
  rgb         video only: per-frame depth and intrinsics from UniDepth V2 (ViT-L), the official
              DELTA default depth source; tracks are lifted to 3D with UniDepth's intrinsics.
  rgbd_fixed  iPhone LiDAR depth and intrinsics.
  rgb_box512_dense, rgb_box704_dense  (optional, clips with a box only: pen, shoelace) DELTA's
              official dense mode (DensePredictor3D, UniDepth V2 at resolution_level 9) on the clip's
              box (BOXES and load_clip(crop=True) in common/track3d_data.py) resized so its long side
              is 512 or 704 pixels (box_model_size, sides multiples of 16), closer to DELTA's training
              resolution. The queries are every 4 recorded box pixels at the reference query frames,
              each snapped to the nearest model pixel, whose track is kept; the snapped point is saved
              as the query. Results are moved back to full-frame pixels (crop_to_full_frame).
  rgb_box704_dense_fps30  (optional, clips with a box only) rgb_box704_dense on every stored frame
              (about 30 fps); the query frames are the same pictures as in the 10 fps runs.
  rgb_box_all  (optional, clips with a box only) the clip's box at the recorded resolution with
              every pixel of frame 0 as a query and no other query frame: one dense pass from frame 0
              over the unresized box, whose whole map (about 1.2 million tracks) is kept as it is.
DELTA tracks in the camera frame and the camera was on a tripod, so camera and world frames are equal.
"""
import argparse
import contextlib
import gc
import itertools
import json
import os
import resource
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT = os.path.abspath(__file__)
HERE = os.path.dirname(SCRIPT)
ROOT = os.path.dirname(HERE)
DELTA_COMMIT = "3367cda1c74d19e73296165f9826b213211678dd"  # must match setup_env.sh

CLIPS = ["pour_lid", "pen", "stir", "shoelace", "paper_fold", "shirt_fold"]
SETTINGS = dict(
    frame_w=512, frame_h=384,       # DELTA's model resolution (4:3, like the recordings)
    target_fps=10, max_frames=200,  # same frame selection as spatracker_v2
    lidar_min_conf=0,               # LiDAR depth is dense; DELTA gets every pixel
    unidepth_chunk=32,              # frames per UniDepth batch (official demo value)
    upsample_factor=4, use_fp16=False,  # official sparse demo defaults
)
# Query points: the exact physical points used by spatracker_v2 (grid at frame 0 plus coarser grids
# at 1/3 and 2/3 of the clip), defined in its 518x392 frames and mapped to DELTA's frames.
REF_SIZE = (518, 392)
REF_GRID, REF_EXTRA_FRACS, REF_EXTRA_GRID, REF_MARGIN = (32, 24), (1 / 3, 2 / 3), (16, 12), 8
# Resized box modes: both sides of the model input are rounded to a multiple of BOX_MULTIPLE.
# DELTA needs multiples of 4 (its dense map is upsampled 4x from stride-4 features and has to cover
# every model pixel, and its position embedding grid is model_resolution // 4). Its encoder's
# convolutions run at strides 2, 4, 8 and 16, so multiples of 16 make every feature level an exact
# fraction of the input, as at the official 384x512 and the 64-multiple boxes.
BOX_MULTIPLE = 16
RESIZED_BOX = dict(depth="unidepth", dense=True, box=True, multiple=BOX_MULTIPLE,
                   model_resolution="box resized to long_side (box_model_size)", unidepth_resolution_level=9,
                   query_step=4, query_frames="reference_query_frames (the pictures of the 10 fps runs)",
                   query_mapping="every 4 recorded box pixels, mapped to model pixels (resize_points) and "
                                 "snapped to the nearest model pixel center, whose track is kept; the "
                                 "snapped point is saved as the query",
                   dense_visibility="official dense threshold, vis > 0.8")
MODES = {
    "rgb": dict(depth="unidepth"),
    "rgbd_fixed": dict(depth="lidar"),
    "rgb_box512_dense": dict(RESIZED_BOX, long_side=512, fps=SETTINGS["target_fps"],
                             max_frames=SETTINGS["max_frames"]),
    "rgb_box704_dense": dict(RESIZED_BOX, long_side=704, fps=SETTINGS["target_fps"],
                             max_frames=SETTINGS["max_frames"]),
    "rgb_box704_dense_fps30": dict(RESIZED_BOX, long_side=704, fps=30, max_frames=None),
    "rgb_box_all": dict(depth="unidepth", dense=True, box=True, all_pixels=True,
                        model_resolution="box size (recorded resolution, no resize)", unidepth_resolution_level=9,
                        fps=SETTINGS["target_fps"], max_frames=SETTINGS["max_frames"], query_frames=[0],
                        query_step=1,
                        queries_to_model="every box pixel of frame 0 (dense_queries step 1, row-major), which is "
                                         "the order of DELTA's dense map; each track is its own pixel's entry, "
                                         "copied whole without a gather",
                        dense_visibility="official dense threshold, vis > 0.8"),
}
DEFAULT_MODES = ["rgb", "rgbd_fixed"]
# Bulky log.json keys that summary.json leaves to the run's own log.json.
DETAIL_KEYS = ("stages", "events", "environment")
# Files of a finished run: a run whose log.json says "ok" is skipped only if they are all there.
RESULT_FILES = ("tracks.npz", "result.npz")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", nargs="+", default=CLIPS)
    p.add_argument("--modes", nargs="+", default=DEFAULT_MODES, choices=list(MODES))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "preprocessed_data"))
    p.add_argument("--common-dir", default=os.path.join(ROOT, "common"))
    p.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    p.add_argument("--repo-dir", default=os.path.join(HERE, "work", "DELTA"),
                   help="DELTA checkout made by setup_env.sh")
    p.add_argument("--ckpt", default=None, help="default: <repo-dir>/checkpoints/densetrack3d.pth")
    p.add_argument("--no-overlay", action="store_true", help="skip overlay.mp4")
    a = p.parse_args()
    repo = os.path.abspath(a.repo_dir)
    return dict(SETTINGS, clips=a.clips, modes=a.modes, data_dir=os.path.abspath(a.data_dir),
                common_dir=os.path.abspath(a.common_dir), out_dir=os.path.abspath(a.out_dir),
                repo_dir=repo, make_overlay=not a.no_overlay,
                ckpt=os.path.abspath(a.ckpt or os.path.join(repo, "checkpoints", "densetrack3d.pth")))


CFG = parse_args()
CODE_PATHS = [SCRIPT, os.path.join(CFG["common_dir"], "track3d_data.py"),
              os.path.join(CFG["common_dir"], "run_log.py")]
sys.path.insert(0, os.path.join(CFG["repo_dir"], "submodules", "UniDepth"))
sys.path.insert(0, CFG["repo_dir"])
sys.path.insert(0, CFG["common_dir"])
os.chdir(CFG["repo_dir"])  # the official code uses paths relative to the repo

from densetrack3d.models.densetrack3d.densetrack3d import DenseTrack3D  # noqa: E402
from densetrack3d.models.densetrack3d.upsample_transformer import UpsampleCrossAttnBlock  # noqa: E402
from densetrack3d.models.predictor.dense_predictor import DensePredictor3D  # noqa: E402
from densetrack3d.models.predictor.predictor import Predictor3D  # noqa: E402
from run_log import RunLog, track_statistics  # noqa: E402
from track3d_data import (BOXES, box_model_size, compact_tracks, crop_to_full_frame,  # noqa: E402
                          dense_queries, has_crop, load_clip, nearest_resize, overlay_subset,
                          reference_query_frames, resize_points, scale_intrinsics)

RUN_CONFIG = {k: CFG[k] for k in SETTINGS}
RUN_CONFIG["delta_commit"] = DELTA_COMMIT

# DELTA's 4D correlation samples a (2r+1)^2 patch per track, frame and feature channel for all
# tracks at once. In dense mode at the box size (about 73,000 low-resolution tracks) that needs
# tens of GB. Each track's correlation is independent of the others, so computing it in chunks of
# tracks gives the same result with bounded memory.
CORR_CHUNK = 8192
_official_4dcorr = DenseTrack3D.get_4dcorr_features


def chunked_4dcorr_features(self, fmaps_pyramid, coords, supp_track_feat):
    n = coords.shape[2]
    if n <= CORR_CHUNK:
        return _official_4dcorr(self, fmaps_pyramid, coords, supp_track_feat)
    return torch.cat([_official_4dcorr(self, fmaps_pyramid, coords[:, :, i:i + CORR_CHUNK],
                                       [f[:, i:i + CORR_CHUNK] for f in supp_track_feat])
                      for i in range(0, n, CORR_CHUNK)], dim=2)


DenseTrack3D.get_4dcorr_features = chunked_4dcorr_features

# The dense upsampler lets every full-resolution pixel attend to its 3x3 low-resolution neighbours,
# again for all pixels at once (about 1.2 million at the box size). Each pixel's row is independent
# (layer norms, a 9-token cross-attention and an MLP), so its blocks also run in chunks of pixels.
UPSAMPLE_CHUNK = 131072
_official_up_block = UpsampleCrossAttnBlock.forward


def chunked_up_block(self, x, context, attn_bias=None):
    n = x.shape[0]
    if n <= UPSAMPLE_CHUNK:
        return _official_up_block(self, x, context, attn_bias)
    return torch.cat([_official_up_block(self, x[i:i + UPSAMPLE_CHUNK], context[i:i + UPSAMPLE_CHUNK],
                                         None if attn_bias is None else attn_bias[i:i + UPSAMPLE_CHUNK])
                      for i in range(0, n, UPSAMPLE_CHUNK)], dim=0)


UpsampleCrossAttnBlock.forward = chunked_up_block

# The encoder runs on every frame of a pass at once; its activations grow with the number of
# frames (tens of GB for a few hundred frames). It uses instance norms only, so every frame is
# encoded independently and frames can go through it in chunks with the same result. None keeps
# the official single batch; only the out-of-memory fallback in dense_pass sets a chunk.
FEATURE_CHUNK = None
_official_extract_features = DenseTrack3D.extract_features


def chunked_extract_features(self, video):
    T = video.shape[1]
    if FEATURE_CHUNK is None or T <= FEATURE_CHUNK:
        return _official_extract_features(self, video)
    outs = None
    for i in range(0, T, FEATURE_CHUNK):
        part = _official_extract_features(self, video[:, i:i + FEATURE_CHUNK])
        if outs is None:  # filled in place, so only one chunk's activations exist at a time
            outs = [p.new_empty((p.shape[0], T) + tuple(p.shape[2:])) for p in part]
        for out, p in zip(outs, part):
            out[:, i:i + p.shape[1]] = p
    return tuple(outs)


DenseTrack3D.extract_features = chunked_extract_features

# Out-of-memory fallback of a dense pass: every retry halves the track and pixel chunks and the
# encoder's frame chunk (official single batch -> FEATURE_FALLBACK frames on the first retry).
# Below the floors the chunks are small next to what is not chunked (feature maps of all frames,
# the dense outputs), so the run gives up.
DEFAULT_CHUNKS = (CORR_CHUNK, UPSAMPLE_CHUNK, FEATURE_CHUNK)
FEATURE_FALLBACK = 64
MIN_CHUNKS = (512, 8192, 8)


def set_chunks(corr, upsample, features):
    global CORR_CHUNK, UPSAMPLE_CHUNK, FEATURE_CHUNK
    CORR_CHUNK, UPSAMPLE_CHUNK, FEATURE_CHUNK = corr, upsample, features


def json_default(o):
    """numpy scalars and arrays inside log fields."""
    if isinstance(o, (np.generic, np.ndarray)):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def write_json(path, obj):
    """Write JSON through a temporary file and os.replace, so a killed run never leaves half a file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=json_default)
    os.replace(tmp, path)


def read_json(path):
    """The JSON in `path`, or None if it is missing or unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def host_memory():
    """Host memory of this process in GiB, recorded at the end of every stage.

    host_rss_peak_gb is the peak resident set since the process started (ru_maxrss, KiB on Linux),
    so it includes earlier runs of the same invocation; host_rss_gb is the resident set now (VmRSS,
    Linux only).
    """
    out = dict(host_rss_peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2))
    try:
        with open("/proc/self/status") as f:
            kib = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))
        out["host_rss_gb"] = round(kib / 2**20, 2)
    except (OSError, StopIteration, ValueError, IndexError):
        pass
    return out


class FileRunLog(RunLog):
    """RunLog that rewrites log.json after every stage, so a killed run still leaves its log, and adds
    the host memory (host_memory) to every stage."""

    def __init__(self, log, path):
        super().__init__(log, code_paths=CODE_PATHS)
        self.path = path
        self.peak_bytes = 0  # GPU peak of this run up to the latest reset_peak
        self.save()

    def save(self):
        write_json(self.path, self.log)

    def reset_peak(self):
        """Fold the GPU peak since the last reset into the run's peak, then reset torch's peak statistics."""
        self.peak_bytes = max(self.peak_bytes, torch.cuda.max_memory_allocated())
        torch.cuda.reset_peak_memory_stats()

    def peak_gb(self):
        """The run's GPU peak across every reset_peak (main resets once before the run's depth stage)."""
        return round(max(self.peak_bytes, torch.cuda.max_memory_allocated()) / 2**30, 1)

    @contextlib.contextmanager
    def stage(self, name, **fields):
        try:
            with super().stage(name, **fields) as entry:
                try:
                    yield entry
                finally:
                    entry.update(host_memory())
        finally:
            self.save()


def to_size(xy, src, dst):
    """Map pixel coordinates between frame sizes (pixel-center convention)."""
    return (np.asarray(xy, np.float64) + 0.5) * np.asarray(dst) / np.asarray(src) - 0.5


def grid_queries(t, nx, ny, W, H, margin):
    xs = np.linspace(margin, W - 1 - margin, nx)
    ys = np.linspace(margin, H - 1 - margin, ny)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([np.full(gx.size, t), gx.ravel(), gy.ravel()], 1)


def make_queries(T, size):
    """Same query points as spatracker_v2, as [t, x, y] in pixels of `size`."""
    q = [grid_queries(0, *REF_GRID, *REF_SIZE, REF_MARGIN)]
    for frac in REF_EXTRA_FRACS:
        t = int(round(frac * (T - 1)))
        if 0 < t < T:
            q.append(grid_queries(t, *REF_EXTRA_GRID, *REF_SIZE, REF_MARGIN))
    q = np.concatenate(q, 0)
    q[:, 1:] = to_size(q[:, 1:], REF_SIZE, size)
    return q.astype(np.float32)


def box_queries(clip_dir, d, step):
    """Dense queries of a box run as [t, x, y] in model pixels, snapped to model pixel centers.

    The requested points are every `step` recorded box pixels at the reference query frames, the
    same physical points in every box mode. DELTA's dense map holds one track per model pixel, so
    each query takes the track of the nearest pixel and the snapped point is saved as the query (a
    track then starts at its query). Interpolating between pixels instead would average the pen's
    and the table's tracks at the pen's edges. For the unresized box the snapping changes nothing.
    Returns the queries and the snap statistics (distances in recorded box pixels).
    """
    bw, bh = (int(v) for v in d["box_size"])
    W, H = (int(v) for v in d["size"])
    frames = reference_query_frames(clip_dir, d["frame_idx"])
    requested = dense_queries(len(d["frame_idx"]), (bw, bh), step, frames=frames)
    snapped = np.clip(np.rint(resize_points(requested[:, 1:], (bw, bh), (W, H))), 0, [W - 1, H - 1])
    queries = np.column_stack([requested[:, 0], snapped]).astype(np.float32)
    dist = np.linalg.norm(resize_points(snapped, (W, H), (bw, bh)) - requested[:, 1:], axis=1)
    snap = dict(median_px=round(float(np.median(dist)), 3), p90_px=round(float(np.percentile(dist, 90)), 3),
                max_px=round(float(dist.max()), 3),
                duplicates=int(len(queries) - len(np.unique(queries, axis=0))))
    return queries, snap


def all_pixel_queries(d, frames):
    """Every pixel of the unresized box at `frames` as [t, x, y], row-major (y outer, x inner).

    The box must reach the model at its recorded size, so each query is a model pixel center and
    its track is that pixel's own entry of DELTA's dense map (track_all_pixels).
    """
    size = tuple(int(v) for v in d["size"])
    if size != tuple(int(v) for v in d["box_size"]):
        raise ValueError(f"all-pixel queries need the box at its recorded size {tuple(d['box_size'])}, got {size}")
    return dense_queries(len(d["frame_idx"]), size, 1, frames=frames)


def model_input_info(m, d, queries):
    """What the model receives, for log.json: frame size, scaling from the recording, queries."""
    W, H = (int(v) for v in d["size"])
    src = d["box_size"] if "box" in d else d["orig_size"]
    sx, sy = W / src[0], H / src[1]
    frames = np.unique(queries[:, 0]).astype(int)
    info = dict(width=W, height=H, multiple=m.get("multiple"), aspect_change_percent=round((sx / sy - 1) * 100, 3),
                scale_x=round(sx, 6), scale_y=round(sy, 6),
                box=[int(v) for v in d["box"]] if "box" in d else None,
                box_size=[int(v) for v in d["box_size"]] if "box" in d else None,
                frames=len(d["frame_idx"]), fps=round(float(d["fps"]), 3), query_frames=frames.tolist(),
                query_frame_numbers=[int(v) for v in d["frame_idx"][frames]], query_step=m.get("query_step"),
                query_subsample=1 if m.get("dense") else None, queries=int(len(queries)))
    if m.get("all_pixels"):
        info["all_pixels"] = True
    return info


def log_queries(runlog, m, d, queries, snap):
    """model_input plus events for the model size, the queries per query frame and the snapping."""
    info = model_input_info(m, d, queries)
    runlog.log["model_input"] = info
    if "box" in d:
        bw, bh = info["box_size"]
        how = (f"resized to {info['width']}x{info['height']} (multiple of {info['multiple']})" if m.get("long_side")
               else "at the recorded resolution")
        runlog.event("model_size", f"box {bw}x{bh} {how}, aspect change {info['aspect_change_percent']:+.3f}%",
                     width=info["width"], height=info["height"], box_size=[bw, bh],
                     aspect_change_percent=info["aspect_change_percent"])
    counts = {str(int(t)): int((queries[:, 0] == t).sum()) for t in np.unique(queries[:, 0])}
    runlog.event("queries", f"{len(queries)} queries at frames {info['query_frames']} "
                 f"(Stray frames {info['query_frame_numbers']})", per_query_frame=counts)
    if snap is not None:
        runlog.event("query_snap", f"queries snapped to model pixel centers: median {snap['median_px']} px, "
                     f"max {snap['max_px']} px in recorded pixels, {snap['duplicates']} duplicates", **snap)
    runlog.save()


def write_overlay(frames, tracks2d, vis, queries, path, fps, trail=8):
    T, H, W, _ = frames.shape
    qx = queries[:, 1]
    hue = (qx - qx.min()) / (np.ptp(qx) + 1e-6) * 170
    hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], 1).astype(np.uint8)[None]
    colors = [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]
    qframe = queries[:, 0].astype(int)
    tmp = path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for t in range(T):
        img = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        for n in np.where((qframe <= t) & (vis[t] > 0.5))[0]:
            t0 = max(qframe[n], t - trail)
            pts = np.round(tracks2d[t0:t + 1, n]).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, colors[n], 1, cv2.LINE_AA)
            cv2.circle(img, (int(pts[-1, 0]), int(pts[-1, 1])), 2, colors[n], -1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", path], check=True)
    os.remove(tmp)


class UniDepth:
    """UniDepth V2 (ViT-L), loaded on first use; the pass for the current clip is cached."""

    def __init__(self):
        self.net = None
        self.key = None
        self.out = None

    def cached(self, clip, video, level):
        """True if the last pass was for this clip, frame array shape and resolution level."""
        return self.key == (clip, video.shape, level)

    def __call__(self, clip, video, level=None):
        if self.cached(clip, video, level):
            return self.out, 0.0
        if self.net is None:
            from unidepth.models import UniDepthV2
            self.net = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").eval()
        # The official default leaves resolution_level unset (200,000 to 600,000 input pixels).
        if level is None:
            if hasattr(self.net, "resolution_level"):
                del self.net.resolution_level
        else:
            self.net.resolution_level = level
        t0 = time.time()
        self.net.to("cuda")
        depth, intrs = [], []
        try:
            with torch.inference_mode():
                frames = torch.from_numpy(video).permute(0, 3, 1, 2)  # T,3,H,W uint8
                for chunk in torch.split(frames, CFG["unidepth_chunk"], dim=0):
                    pred = self.net.infer(chunk.cuda())  # same call as the official demo
                    depth.append(pred["depth"].squeeze(1).float().cpu().numpy())
                    intrs.append(pred["intrinsics"].float().cpu().numpy())
        finally:
            self.net.to("cpu")
            torch.cuda.empty_cache()
        self.key = (clip, video.shape, level)
        self.out = dict(depth=np.concatenate(depth).astype(np.float32),
                        intrinsics=np.concatenate(intrs).astype(np.float32))
        return self.out, time.time() - t0


def oom_location(exc, n=4):
    """Where an out-of-memory error was raised, innermost last: the innermost `n` frames of DELTA's
    code and of this script (which part of the model ran out), then the innermost frame overall
    (usually inside torch)."""
    tb = traceback.extract_tb(exc.__traceback__)
    own = [f for f in tb if f.filename == SCRIPT or f.filename.startswith(CFG["repo_dir"] + os.sep)][-n:]
    if tb and not (own and own[-1] is tb[-1]):
        own.append(tb[-1])
    return [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in own]


def dense_pass(predictor, vid, vdepth, K, t0, runlog, **fields):
    """DensePredictor3D from query frame t0 on, retried with smaller chunks after running out of memory.

    The chunked patches above give the same result at any chunk size, so a retry changes only the
    memory and the speed. Each attempt is a stage and each fallback an event in log.json; the
    smaller chunks stay for the rest of the run. torch's peak statistics are reset before every
    attempt (the run's peak is kept in runlog), so a stage's attempt_peak_gb is that attempt's own
    peak and a failed attempt's peak does not hide what the final chunks need.
    """
    for attempt in itertools.count(1):
        chunks = (CORR_CHUNK, UPSAMPLE_CHUNK, FEATURE_CHUNK)
        runlog.reset_peak()
        try:
            with runlog.stage("dense_pass", query_frame=t0, attempt=attempt, corr_chunk=chunks[0],
                              upsample_chunk=chunks[1], feature_chunk=chunks[2], **fields) as entry:
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=CFG["use_fp16"]):
                        return predictor(vid, vdepth, grid_query_frame=t0,
                                         predefined_intrs=torch.from_numpy(K).cuda())
                finally:
                    entry["attempt_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except torch.cuda.OutOfMemoryError as e:
            error = f"{type(e).__name__}: {str(e)[:500]}"
            where = oom_location(e)
        # The failed pass's tensors are released with the exception at the end of the except block;
        # gc.collect also frees any that a reference cycle through its frames still holds.
        gc.collect()
        torch.cuda.empty_cache()
        smaller = (chunks[0] // 2, chunks[1] // 2, FEATURE_FALLBACK if chunks[2] is None else chunks[2] // 2)
        tried = f"corr chunk {chunks[0]}, upsample chunk {chunks[1]}, feature chunk {chunks[2] or 'all frames'}"
        if any(s < floor for s, floor in zip(smaller, MIN_CHUNKS)):
            runlog.event("oom_give_up", f"query frame {t0}, attempt {attempt}: out of memory with {tried}; the "
                         "chunks are at their floors, giving up", error=error, where=where, query_frame=t0,
                         attempt=attempt)
            raise RuntimeError(f"out of memory at query frame {t0} after {attempt} attempts (last: {tried}): {error}")
        runlog.log["oom_fallbacks"] = runlog.log.get("oom_fallbacks", 0) + 1  # also in summary.json
        runlog.event("oom_fallback", f"query frame {t0}, attempt {attempt}: out of memory with {tried}; retrying "
                     f"with corr chunk {smaller[0]}, upsample chunk {smaller[1]}, feature chunk {smaller[2]}",
                     error=error, where=where, query_frame=t0, attempt=attempt, tried=list(chunks),
                     next=list(smaller))
        set_chunks(*smaller)


def track_dense(predictor, vid, vdepth, K, queries, frame_idx, runlog):
    """DELTA's official dense mode once per query frame, kept at the query pixels.

    DensePredictor3D tracks every pixel of its model grid from the query frame on, row-major. The
    queries sit on pixel centers of the input frames, mapped with the predictor's align_corners
    resize (an identity when the frames already have the model size). Before its query frame a
    track holds its query-frame values with visibility zero.
    """
    T, H, W = vid.shape[1], vid.shape[3], vid.shape[4]
    h, w = predictor.interp_shape
    n = len(queries)
    uv, xyz = np.zeros((T, n, 2), np.float32), np.zeros((T, n, 3), np.float32)
    depth, vis, conf = (np.zeros((T, n), np.float32) for _ in range(3))
    runlog.event("chunks", f"dense chunks: corr {CORR_CHUNK} tracks, upsample {UPSAMPLE_CHUNK} pixels, encoder "
                 "all frames at once", corr_chunk=CORR_CHUNK, upsample_chunk=UPSAMPLE_CHUNK, feature_chunk=None)
    for t0 in np.unique(queries[:, 0]).astype(int).tolist():
        started = time.time()
        sel = np.flatnonzero(queries[:, 0] == t0)
        out = dense_pass(predictor, vid, vdepth, K, t0, runlog, frame_number=int(frame_idx[t0]),
                         frames=T - t0, queries=len(sel))
        with runlog.stage("dense_gather", query_frame=t0, queries=len(sel)):
            mx = np.rint(queries[sel, 1] * (w - 1) / (W - 1)).astype(np.int64)
            my = np.rint(queries[sel, 2] * (h - 1) / (H - 1)).astype(np.int64)
            ids = torch.from_numpy(my * w + mx).cuda()
            uv[t0:, sel] = out["trajs_uv"][0][:, ids].float().cpu().numpy()
            depth[t0:, sel] = out["trajs_depth"][0][:, ids, 0].float().cpu().numpy()
            vis[t0:, sel] = out["vis"][0][:, ids].float().cpu().numpy()
            conf[t0:, sel] = out["conf"][0][:, ids].float().cpu().numpy()
            xyz[t0:, sel] = out["trajs_3d_dict"]["coords"][0][:, ids].float().cpu().numpy()
            for a in (uv, depth, xyz):
                a[:t0, sel] = a[t0, sel]
        del out
        torch.cuda.empty_cache()
        print(f"[dense] query frame {t0}: frames {t0}-{T - 1}, {len(sel)} queries, {time.time() - started:.0f} s",
              flush=True)
    return dict(uv=uv, track_depth=depth, vis=vis, conf=conf, xyz=xyz)


def to_host(t):
    """A CUDA tensor as a C-contiguous float32 numpy array (a boolean visibility becomes 0/1)."""
    return t.float().contiguous().cpu().numpy()


def track_all_pixels(predictor, vid, vdepth, K, queries, frame_idx, runlog):
    """DELTA's official dense mode from frame 0, with every pixel of its map kept.

    The queries are every model pixel of frame 0, row-major, which is the order of DensePredictor3D's
    (h w) output axis, so each output is copied to the host as it is: the same tracks as track_dense's
    gather (whose index my * w + mx is then 0, 1, 2, ...) without 1.2 million-index copies on the
    GPU. The order is checked before the pass. Each output is copied and released before the next,
    so the GPU holds the dense outputs only once and the host gets one float32 copy of each.
    """
    T, H, W = vid.shape[1], vid.shape[3], vid.shape[4]
    h, w = (int(v) for v in predictor.interp_shape)
    n = len(queries)
    ys, xs = np.divmod(np.arange(n), w)
    if ((h, w) != (H, W) or n != h * w or (queries[:, 0] != 0).any()
            or not (np.array_equal(queries[:, 1], xs) and np.array_equal(queries[:, 2], ys))):
        raise ValueError(f"all-pixel queries must be every pixel of the {w}x{h} model map at frame 0, row-major "
                         f"(frames {W}x{H}, {n} queries)")
    del ys, xs
    runlog.event("chunks", f"dense chunks: corr {CORR_CHUNK} tracks, upsample {UPSAMPLE_CHUNK} pixels, encoder "
                 "all frames at once", corr_chunk=CORR_CHUNK, upsample_chunk=UPSAMPLE_CHUNK, feature_chunk=None)
    started = time.time()
    out = dense_pass(predictor, vid, vdepth, K, 0, runlog, frame_number=int(frame_idx[0]), frames=T, queries=n,
                     all_pixels=True)
    with runlog.stage("dense_copy", query_frame=0, queries=n, all_pixels=True) as entry:
        if tuple(out["trajs_uv"].shape) != (1, T, n, 2):
            raise ValueError(f"dense map {tuple(out['trajs_uv'].shape)} does not hold {n} tracks over {T} frames")
        uv = to_host(out.pop("trajs_uv")[0])                     # T,N,2 in frame pixels
        depth = to_host(out.pop("trajs_depth")[0, ..., 0])       # T,N
        out["trajs_3d_dict"].pop("vis")                          # the same tensor as out["vis"]
        vis = to_host(out.pop("vis")[0])                         # T,N (0/1)
        conf = to_host(out.pop("conf")[0])                       # T,N
        xyz = to_host(out.pop("trajs_3d_dict")["coords"][0])     # T,N,3 camera frame
        del out
        torch.cuda.empty_cache()
        entry["host_bytes"] = sum(a.nbytes for a in (uv, depth, vis, conf, xyz))
    print(f"[dense] query frame 0: frames 0-{T - 1}, {n} queries (every pixel), {time.time() - started:.0f} s",
          flush=True)
    return dict(uv=uv, track_depth=depth, vis=vis, conf=conf, xyz=xyz)


def run_one(clip, mode, d, predictor, unidepth, runlog):
    m = MODES[mode]
    video = d["video"]  # T,H,W,3 uint8 at the mode's frame size (for a box mode, the model size)
    T, H, W, _ = video.shape
    set_chunks(*DEFAULT_CHUNKS)  # an out-of-memory fallback of an earlier run does not carry over
    depth_s = 0.0
    if m["depth"] == "lidar":
        with runlog.stage("depth", source="lidar", frames=T, size=[W, H]):
            depth = d["depth"].astype(np.float32)
            intrs = d["intrinsics"].astype(np.float32)
    else:
        level = m.get("unidepth_resolution_level")
        with runlog.stage("depth", source="unidepth", resolution_level=level, frames=T, size=[W, H],
                          chunk=CFG["unidepth_chunk"], cached=unidepth.cached(clip, video, level)):
            u, depth_s = unidepth(clip, video, level)
            depth, intrs = u["depth"].copy(), u["intrinsics"].copy()
    # one pinhole model per run, as DELTA's 3D conversion takes a single intrinsics matrix
    K = np.median(intrs, axis=0).astype(np.float32)

    vid = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().cuda()  # 1,T,3,H,W in 0..255
    vdepth = torch.from_numpy(depth)[None, :, None].float().cuda()           # 1,T,1,H,W
    if m.get("dense"):
        if m.get("all_pixels"):
            queries, snap = all_pixel_queries(d, m["query_frames"]), None
        else:
            queries, snap = box_queries(os.path.join(CFG["data_dir"], clip), d, m["query_step"])
        log_queries(runlog, m, d, queries, snap)
        track = track_all_pixels if m.get("all_pixels") else track_dense
        r = track(predictor, vid, vdepth, K, queries, d["frame_idx"], runlog)
        return dict(queries=queries, **r, depth=depth, intrinsics=intrs, K=K, T=T, H=H, W=W,
                    depth_s=depth_s)
    queries = make_queries(T, (W, H))
    log_queries(runlog, m, d, queries, None)
    with runlog.stage("sparse_pass", frames=T, queries=len(queries)):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=CFG["use_fp16"]):
            out = predictor(vid, vdepth, queries=torch.from_numpy(queries)[None].cuda(), segm_mask=None,
                            grid_size=0, grid_query_frame=0, backward_tracking=False,
                            predefined_intrs=torch.from_numpy(K).cuda())
    with runlog.stage("sparse_gather", queries=len(queries)):
        uv = out["trajs_uv"][0].float().cpu().numpy()            # T,N,2 in frame pixels
        d_e = out["trajs_depth"][0, ..., 0].float().cpu().numpy()  # T,N
        vis = out["vis"][0].float().cpu().numpy()                 # T,N (0/1)
        conf = out["conf"][0].float().cpu().numpy() if out.get("conf") is not None else vis
        xyz = out["trajs_3d_dict"]["coords"][0].float().cpu().numpy()  # T,N,3 camera frame
    return dict(queries=queries, uv=uv, track_depth=d_e, vis=vis, conf=conf.reshape(vis.shape),
                xyz=xyz, depth=depth, intrinsics=intrs, K=K, T=T, H=H, W=W, depth_s=depth_s)


def saved_track_statistics(tracks):
    """track_statistics of a tracks.npz dict, in the pixels of its tracks2d_orig (the full frame)."""
    queries = np.array(tracks["queries"], np.float32, copy=True)
    size = tuple(int(v) for v in tracks["size"])
    orig = tuple(int(v) for v in tracks["orig_size"])
    if size != orig:  # runs without a box keep their queries in model pixels
        queries[:, 1:] = to_size(queries[:, 1:], size, orig)
    return track_statistics(queries, tracks["tracks2d_orig"], tracks["vis"], orig, tracks3d=tracks["tracks3d_cam"])


def save_outputs(clip, mode, d, r, out_dir, runlog):
    T, H, W = r["T"], r["H"], r["W"]
    ow, oh = d["orig_size"]
    eye = np.repeat(np.eye(4, dtype=np.float32)[None], T, 0)
    dense = MODES[mode].get("dense", False)
    with runlog.stage("prepare_tracks", box_to_full_frame="box" in d, compact=dense):
        # An all-pixel run sees the box at orig_size (all_pixel_queries checks it), where to_size is the
        # identity; skipping it spares two float64 copies of 1.2 million tracks. crop_to_full_frame
        # copies tracks2d and tracks2d_orig before shifting them, so sharing r["uv"] here is safe.
        if MODES[mode].get("all_pixels"):
            uv_orig = r["uv"]
        else:
            uv_orig = to_size(r["uv"], (W, H), (ow, oh)).astype(np.float32)
        tracks = dict(
            queries=r["queries"], tracks2d=r["uv"], tracks2d_orig=uv_orig,
            track_depth=r["track_depth"], tracks3d_cam=r["xyz"], tracks3d_world=r["xyz"],
            vis=r["vis"], conf=r["conf"], c2w=eye, intrinsics=np.repeat(r["K"][None], T, 0),
            frame_idx=d["frame_idx"], timestamps=d["timestamps"], fps=np.float32(d["fps"]),
            size=np.array([W, H]), orig_size=np.array(d["orig_size"]), mode=mode,
            settings=json.dumps(MODES[mode]))
        if "box" in d:
            # Model pixels so far (queries, tracks2d, intrinsics); with model_size they are moved to
            # recorded box pixels when the box was resized, then shifted to the full frame.
            tracks = crop_to_full_frame(tracks, d["box"], d["full_size"], model_size=(W, H))
        if dense:
            tracks = compact_tracks(tracks)
    path = os.path.join(out_dir, "tracks.npz")
    with runlog.stage("write_tracks", file="tracks.npz", tracks=len(r["queries"]), frames=T) as entry:
        np.savez_compressed(path, **tracks)
        entry["bytes"] = os.path.getsize(path)
    with runlog.stage("track_stats"):
        runlog.log["track_stats"] = saved_track_statistics(tracks)
    del tracks

    # per-frame geometry for the viewer's point cloud, at most 336 px wide like spatracker_v2
    scale = min(1.0, 336 / W, 336 / H)
    h, w = int(H * scale), int(W * scale)
    path = os.path.join(out_dir, "result.npz")
    with runlog.stage("write_result", file="result.npz", size=[w, h], frames=T) as entry:
        # Match the pixel centers of the resized RGB when sampling depth and projecting the cloud.
        depth = nearest_resize(r["depth"], w, h)
        video = F.interpolate(torch.from_numpy(d["video"]).permute(0, 3, 1, 2).float() / 255, size=(h, w),
                              mode="bilinear", align_corners=False).numpy()
        K = np.repeat(scale_intrinsics(r["K"], (W, H), (w, h))[None], T, 0)
        np.savez_compressed(
            path, extrinsics=eye, intrinsics=K.astype(np.float32),
            depths=depth.astype(np.float32), video=video.astype(np.float16),
            # Dense runs keep their tracks in tracks.npz only, so result.npz stays small.
            **({} if dense else dict(coords=r["xyz"].astype(np.float32),
                                     visibs=r["vis"][..., None].astype(np.float32))))
        entry["bytes"] = os.path.getsize(path)

    warnings = []
    if CFG["make_overlay"]:
        ids = overlay_subset(len(r["queries"]))  # every track of a sparse run
        try:
            with runlog.stage("write_overlay", file="overlay.mp4", tracks=len(ids), frames=T) as entry:
                path = os.path.join(out_dir, "overlay.mp4")
                write_overlay(d["video"], r["uv"][:, ids], r["vis"][:, ids], r["queries"][ids], path, d["fps"])
                entry["bytes"] = os.path.getsize(path)
        except Exception as e:
            warnings.append(f"overlay failed: {e!r}")
            runlog.event("warning", warnings[-1])
    return warnings


def build_predictor(dense, resolution):
    """DELTA at a model resolution. Its 2D position embedding is built for that grid at init."""
    model = DenseTrack3D(stride=4, window_len=16, add_space_attn=True, num_virtual_tracks=64,
                         model_resolution=resolution, upsample_factor=CFG["upsample_factor"])
    with open(CFG["ckpt"], "rb") as f:
        state_dict = torch.load(f, map_location="cpu")
    if "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict, strict=False)  # as in the official demo
    return (DensePredictor3D if dense else Predictor3D)(model=model).eval().cuda()


def print_summary(rows):
    print(f"\n{'clip':11s} {'mode':22s} {'status':7s} {'frames':>6s} {'fps':>5s} {'infer_s':>8s} "
          f"{'peak_gb':>7s}  note")
    for r in rows:
        note = r.get("error") or "; ".join(r.get("warnings") or [])
        print(f"{r['clip']:11s} {r['mode']:22s} {r.get('status', ''):7s} {str(r.get('frames', '')):>6s} "
              f"{str(r.get('fps', '')):>5s} {str(r.get('infer_s', '')):>8s} {str(r.get('peak_gb', '')):>7s}  "
              f"{note[:80]}")


def input_size(clip, m):
    """(width, height) for load_clip: a resized box, None for the box at the recorded size, or the frames."""
    if m.get("long_side"):
        x0, y0, x1, y1 = BOXES[clip]
        return box_model_size((x1 - x0, y1 - y0), m["long_side"], m["multiple"])
    if m.get("box"):
        return None
    return CFG["frame_w"], CFG["frame_h"]


def main():
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)")
    unidepth = UniDepth()
    predictor, predictor_key = None, None

    jobs = [(clip, mode) for clip in CFG["clips"] for mode in CFG["modes"]
            if not MODES[mode].get("box") or has_crop(os.path.join(CFG["data_dir"], clip))]
    for clip in CFG["clips"]:
        for mode in CFG["modes"]:
            if (clip, mode) not in jobs:
                print(f"{clip}/{mode}: no box crop for this clip (common/export_crops.py), skipped")
    os.makedirs(CFG["out_dir"], exist_ok=True)
    summary_path = os.path.join(CFG["out_dir"], "summary.json")
    # Rows of earlier invocations stay; a run of this invocation replaces its (clip, mode) row.
    summary = {(row.get("clip"), row.get("mode")): row for row in read_json(summary_path) or []}
    rows, t_start, n_new = [], time.time(), 0

    def record_run(row):
        rows.append(row)
        summary[(row["clip"], row["mode"])] = {k: v for k, v in row.items() if k not in DETAIL_KEYS}
        write_json(summary_path, list(summary.values()))

    d, d_key = None, None
    for i, (clip, mode) in enumerate(jobs, 1):
        tag = f"[{i}/{len(jobs)}] {clip}/{mode}"
        out_dir = os.path.join(CFG["out_dir"], clip, mode)
        log_path = os.path.join(out_dir, "log.json")
        old = read_json(log_path)
        if old is not None and old.get("status") == "ok":
            missing = [name for name in RESULT_FILES if not os.path.isfile(os.path.join(out_dir, name))]
            if not missing:
                print(f"{tag}: already done, skipped")
                record_run(old)
                continue
            print(f"{tag}: log.json says ok but {', '.join(missing)} is missing, running it again")
        os.makedirs(out_dir, exist_ok=True)
        m = MODES[mode]
        log = dict(clip=clip, mode=mode, gpu=gpu, settings=m, config=RUN_CONFIG, status="running")
        runlog = FileRunLog(log, log_path)
        t0 = time.time()
        box = bool(m.get("box"))
        fps = m.get("fps", CFG["target_fps"])
        max_frames = m.get("max_frames", CFG["max_frames"])
        peak_started = False  # set once this run's GPU peak statistics are reset (before depth)
        try:
            size = input_size(clip, m)
            clip_key = (clip, size, box, fps, max_frames)
            if d_key != clip_key:
                d, d_key = None, None
                with runlog.stage("load_clip", clip=clip, target_fps=fps, max_frames=max_frames, crop=box,
                                  requested_size=size) as entry:
                    d = load_clip(os.path.join(CFG["data_dir"], clip), fps=fps, max_frames=max_frames, size=size,
                                  crop=box)
                    if m.get("long_side") and tuple(d["box"]) != tuple(BOXES[clip]):
                        raise ValueError(f"{clip}: crop.npz box {d['box']} differs from BOXES {BOXES[clip]}, "
                                         "from which the model size was computed")
                    entry.update(frames=len(d["frame_idx"]), fps=round(float(d["fps"]), 3), size=list(d["size"]),
                                 box=list(d["box"]) if box else None, box_size=list(d["box_size"]) if box else None)
                d_key = clip_key
                print(f"[data] {clip}: {len(d['frame_idx'])} frames at {d['fps']:.1f} fps, "
                      f"{d['size'][0]}x{d['size'][1]}" + (f", box {d['box']}" if box else ""))
            else:
                runlog.event("load_clip", f"reusing the {len(d['frame_idx'])} frames loaded for the previous run",
                             frames=len(d["frame_idx"]), size=list(d["size"]))
            # A box run tracks at the size of its (possibly resized) box frames, given as (H, W);
            # every other mode at the official resolution.
            resolution = (d["size"][1], d["size"][0]) if box else (384, 512)
            key = (m.get("dense", False), tuple(resolution))
            if predictor_key != key:
                predictor, predictor_key = None, None
                torch.cuda.empty_cache()
                with runlog.stage("build_model", dense=key[0], model_resolution=list(resolution),
                                  checkpoint=CFG["ckpt"]):
                    predictor = build_predictor(*key)
                predictor_key = key
            else:
                runlog.event("build_model", "reusing the model of the previous run", dense=key[0],
                             model_resolution=list(resolution))
            log["model_resolution"] = list(resolution)
            if box:
                log["box"] = list(d["box"])
            torch.cuda.empty_cache()
            runlog.event("peak_reset", "GPU peak memory statistics reset; peak_gb covers depth, inference and "
                         "saving. Dense passes reset them again before every attempt, so torch_peak_so_far_gb "
                         "counts from the latest reset; peak_gb keeps the run's peak across the resets")
            torch.cuda.reset_peak_memory_stats()
            peak_started = True
            infer_start = time.time()
            r = run_one(clip, mode, d, predictor, unidepth, runlog)
            infer_s = time.time() - infer_start
            warnings = save_outputs(clip, mode, d, r, out_dir, runlog)
            log.update(status="ok", frames=int(r["T"]), fps=round(float(d["fps"]), 2),
                       queries=int(len(r["queries"])), depth_s=round(r["depth_s"], 1),
                       infer_s=round(infer_s, 1), total_s=round(time.time() - t0, 1),
                       peak_gb=runlog.peak_gb(),
                       intrinsics_used=r["K"].round(2).tolist(), warnings=warnings)
            if m.get("dense"):  # chunk sizes the dense passes ended with, after any out-of-memory fallback
                log.update(oom_fallbacks=log.get("oom_fallbacks", 0),
                           final_chunks=[CORR_CHUNK, UPSAMPLE_CHUNK, FEATURE_CHUNK])
            del r
        except Exception as e:  # keep going with the other runs
            log.update(status="error", error=repr(e), traceback=traceback.format_exc())
            # A failed (e.g. out-of-memory) run keeps its peak across the dense-pass resets, as in the
            # other runners. Before this run's reset the statistics still hold an earlier run's peak.
            if peak_started:
                try:
                    log.setdefault("peak_gb", runlog.peak_gb())
                except Exception as exc:
                    log.setdefault("warnings", []).append(f"run peak memory unavailable: {exc!r}")
        finally:  # also after an interrupt, which leaves status "running" for the next invocation
            runlog.finish(out_dir)
            write_json(log_path, log)
        record_run(log)
        n_new += 1
        elapsed = time.time() - t_start
        left = elapsed / n_new * (len(jobs) - i)
        msg = {k: log.get(k) for k in ("frames", "fps", "queries", "infer_s", "peak_gb", "oom_fallbacks", "error")}
        print(f"{tag}: {log['status']} {msg} | {elapsed / 60:.1f} min so far, about {left / 60:.0f} min left")

    print_summary(rows)
    n_ok = sum(r.get("status") == "ok" for r in rows)
    print(f"\nDone: {n_ok} of {len(jobs)} runs ok. Results: {CFG['out_dir']}")
    sys.exit(0 if n_ok == len(jobs) else 1)


if __name__ == "__main__":
    main()

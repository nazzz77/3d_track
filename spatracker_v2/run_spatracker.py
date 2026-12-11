"""Run SpatialTrackerV2 on every preprocessed clip and setting.

Made for UMD's Zaratan cluster (see run_spatracker.sbatch), but works on any Linux GPU machine
prepared with setup_env.sh. Clips are read from ../preprocessed_data with common/track3d_data.py,
the loader shared by all methods, so every method sees the same frames.

Results go to results/<clip>/<mode>/ next to this script:
  tracks.npz   tracks for the viser comparison viewer (2D, 3D in camera and world frames, visibility)
  result.npz   official tapip3d format
  overlay.mp4  2D tracks drawn on the video, the quickest check
  viz.html     official 3D viewer (open in a browser; it loads three.js from the internet)
  log.json     settings, runtime, GPU memory and errors, plus timed stages (loading, front model,
               every tracking chunk, every file written), events (chunk progress, out-of-memory
               fallbacks, warnings), the environment and track statistics (common/run_log.py). It is
               rewritten after every stage with status "running", so a killed run still leaves one.
  gpu_trace.csv  nvidia-smi memory and utilisation during the run
results/summary.json lists every run, merged by clip and mode with the runs of earlier invocations
(without the stages, events and environment). Each run is saved as soon as it ends and finished
runs are skipped, so the job can simply be submitted again after a failure or a timeout; runs
finished before keep_every_query (no matching config.query_filter in log.json) are run again.

Settings (--modes):
  rgb         video only: depth, intrinsics and camera poses from the SpatialTrackerV2 front model
              (same as the official inference.py --data_type RGB).
  rgbd_fixed  iPhone LiDAR depth + intrinsics, camera fixed at identity (tripod), fixed_cam=True and
              replace_ratio=1.0 as in the official evaluation script with ground-truth depth.
  rgb_static  (optional) front-model depth and intrinsics, camera fixed at identity, fixed_cam=True.
  rgbd_demo   (optional) iPhone LiDAR depth + intrinsics with the official inference.py RGBD settings
              (camera starts at identity and is optimized: fixed_cam=False, replace_ratio=0.2).
  rgb_box512_dense, rgb_box704_dense  (optional, clips with a box only: pen, shoelace) dense rgb
              tracking on the clip's box (BOXES and load_clip(crop=True) in common/track3d_data.py)
              resized so that its long side is 512 or 704 px and both sides are multiples of 4
              (box_model_size; pen 512x304 / 704x416, shoelace 512x480 / 704x664). The frames and the
              tracker resolution are that size; preprocess_image resizes the front model's input to
              518 wide, and the depth stage is the shorter side rounded down to a multiple of 14.
              Queries: every 4 recorded box px at the reference query frames thinned to every other
              row and column (every 8 recorded px), passed to the model as fractional model pixels
              and saved in full-frame pixels (crop_to_full_frame).
  rgb_box_all  (optional, clips with a box only) the clip's box at the recorded resolution (10 fps,
              front model 518 wide, tracker at the box size, depth stage pen 826 / shoelace 1022) with
              queries on frame 0 only, every 8 box pixels (pen 18,304, shoelace 17,408), passed as they
              are (box pixels are model pixels). Query chunks start at 2048 and halve on GPU
              out-of-memory down to 256. This mode never drops frames: an out-of-memory past that (or
              in the front model) ends the run with status "oom".
rgb and rgbd_fixed are the two groups used to compare methods: video only, and with LiDAR depth.
"""
import pycolmap  # noqa: F401  (imported first, as in the official inference.py)
import argparse
import contextlib
import json
import os
import random
import resource
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THIS = os.path.abspath(__file__)
HERE = os.path.dirname(THIS)
ROOT = os.path.dirname(HERE)
SPA_COMMIT = "7e12274c52077860cebfe007a6290777db43b63c"  # must match setup_env.sh

# pour_lid: open the lid and pour water, pen: move a pen from a bowl to the table,
# stir: stir vegetables, shoelace: tie a shoelace, paper_fold: fold paper, shirt_fold: fold a shirt
CLIPS = ["pour_lid", "pen", "stir", "shoelace", "paper_fold", "shirt_fold"]
SETTINGS = dict(
    frame_w=518, frame_h=392,       # 4:3, same size as the official RGB preprocessing output
    target_fps=10, max_frames=200,  # sample 30 fps down to 10 fps; larger stride above 200 frames (model window)
    grid=[32, 24],                  # query grid on frame 0 (768 points)
    extra_query_fracs=[1 / 3, 2 / 3],  # hands enter later, so add query points at these times
    extra_grid=[16, 12],
    lidar_min_conf=1,               # LiDAR confidence is 0/1/2; depth below this level is ignored
    vo_points=756,                  # official default number of support points
)
# Settings shared by the resized box modes rgb_box<L>_dense below (box_mode() in
# common/track3d_data.py reads L and the frame rate from the name; main() checks that they agree).
BOX_RESIZED = dict(
    depth="front", camera="front", fixed_cam=False, replace_ratio=0.2, dense=True, box=True, fps=10,
    multiple=4,  # TrackRefiner3D asserts that H and W are multiples of its stride, 4
    front_size="518 wide", track_resolution="model size (the resized box)",
    depth_resolution="model size's shorter side, multiple of 14",
    query_step=4,  # the requested grid, in recorded box pixels, as for every other method
    query_subsample=2,
    query_subsample_reason="every other row and column of the 4 px grid (recorded px 2, 10, 18, ...): "
                           "each 2048-query chunk costs about 45 s, mostly CPU bundle adjustment, so the "
                           "full grid would take 70-85 min per run",
    queries_to_model="fractional model pixels (resize_points from recorded box pixels), not snapped",
    query_chunk=4096,      # first chunk size; halved on GPU out-of-memory,
    min_query_chunk=512)   # down to this size, after which main() drops frames
MODES = {
    "rgb": dict(depth="front", camera="front", fixed_cam=False, replace_ratio=0.2),
    "rgbd_fixed": dict(depth="lidar", camera="identity", fixed_cam=True, replace_ratio=1.0),
    "rgb_static": dict(depth="front", camera="identity", fixed_cam=True, replace_ratio=0.2),
    "rgbd_demo": dict(depth="lidar", camera="identity", fixed_cam=False, replace_ratio=0.2),
    "rgb_box512_dense": dict(BOX_RESIZED, long_side=512),
    "rgb_box704_dense": dict(BOX_RESIZED, long_side=704),
    # Pavan's "track all pixels" in the box, as far as per-chunk bundle adjustment allows.
    "rgb_box_all": dict(depth="front", camera="front", fixed_cam=False, replace_ratio=0.2,
                        dense=True, box=True, fps=10, max_frames=SETTINGS["max_frames"],
                        input_size="the box at the recorded resolution (no resize)", front_size="518 wide",
                        track_resolution="box size", depth_resolution="box's shorter side, multiple of 14",
                        query_frames=[0], query_step=8, all_pixels=False,
                        query_step_reason="every pixel would be 1.1-1.2 M queries, 540-1150 chunks of 2048 or "
                                          "1024 at about 45 s each (mostly CPU bundle adjustment), 7-14 h per clip",
                        queries_to_model="box pixel centres as they are (the tracker runs at the box size)",
                        # known limitation, as in every box mode: the 3D rays are tilted, the 2D tracks are not
                        principal_point="the front model's: it assumes the image centre and bundle adjustment "
                                        "keeps it, so it is the box centre, not the camera's (pen 141 px, "
                                        "shoelace 259 px away, 3D rays tilted about 6 / 11 deg)",
                        query_chunk=2048,      # 4096 ran out of GPU memory at 704 px; halved on out-of-memory
                        min_query_chunk=256,   # down to this size, after which the run ends with status "oom"
                        drop_frames_on_oom=False),
}
# Official depth-stage and tracker resolutions, read from the loaded model in main().
OFFICIAL_RES = {}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", nargs="+", default=CLIPS)
    p.add_argument("--modes", nargs="+", default=["rgb", "rgbd_fixed"], choices=list(MODES))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "preprocessed_data"))
    p.add_argument("--common-dir", default=os.path.join(ROOT, "common"))
    p.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    p.add_argument("--repo-dir", default=os.path.join(HERE, "work", "SpaTrackerV2"),
                   help="SpatialTrackerV2 checkout made by setup_env.sh")
    p.add_argument("--no-overlay", action="store_true", help="skip overlay.mp4")
    p.add_argument("--no-html", action="store_true", help="skip viz.html")
    a = p.parse_args()
    return dict(SETTINGS, clips=a.clips, modes=a.modes, data_dir=os.path.abspath(a.data_dir),
                common_dir=os.path.abspath(a.common_dir), out_dir=os.path.abspath(a.out_dir),
                repo_dir=os.path.abspath(a.repo_dir), make_overlay=not a.no_overlay,
                make_html=not a.no_html)


CFG = parse_args()
sys.path.insert(0, CFG["repo_dir"])
sys.path.insert(0, CFG["common_dir"])
os.chdir(CFG["repo_dir"])  # the official code uses paths relative to the repo

import models.SpaTrackV2.models.SpaTrack as spatrack_module  # noqa: E402
from models.SpaTrackV2.models.predictor import Predictor  # noqa: E402
from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track  # noqa: E402
from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image  # noqa: E402
from run_log import RunLog, track_statistics  # noqa: E402
from track3d_data import (BOXES, box_mode, box_model_size, compact_tracks,  # noqa: E402
                          crop_to_full_frame, dense_queries, has_crop, load_clip, overlay_subset,
                          query_frames, reference_query_frames, resize_points)

AMP = dict(device_type="cuda", dtype=torch.bfloat16)  # the official code runs in bf16
RUN_CONFIG = {k: CFG[k] for k in SETTINGS}
RUN_CONFIG["spa_commit"] = SPA_COMMIT
RUN_CONFIG["query_filter"] = "off: every query is tracked and keeps its index"
# Files whose hashes go into every log.json, so a log names the code that produced it.
CODE_PATHS = [THIS, os.path.join(CFG["common_dir"], "track3d_data.py"),
              os.path.join(CFG["common_dir"], "run_log.py")]
# Detailed parts of log.json left out of summary.json, which keeps one short row per run.
SUMMARY_SKIP = ("environment", "stages", "events")


def keep_every_query(features, coords, interp_mode="bilinear"):
    """Stand-in for sample_features5d in SpaTrack.py, where its only use is the query filter.

    With full_point=False, SpaTrack.forward samples the depth confidence at the first segment's
    queries, drops those below 0.5 and pads the list with random copies of the kept ones. The
    output tracks then no longer line up with the input queries (forward_stream un-sorts them by
    index), and a query chunk with no confident query fails in torch.randint. Every query counts as
    confident here, so each output track belongs to its own query. Nothing else in SpaTrack.py uses
    sample_features5d; the depth confidence still drives support points and bundle adjustment.
    """
    return torch.ones(*coords.shape[:3], features.shape[2], device=coords.device, dtype=features.dtype)


spatrack_module.sample_features5d = keep_every_query


def json_default(obj):
    """numpy scalars and arrays in log.json."""
    return obj.tolist() if hasattr(obj, "tolist") else str(obj)


def write_json(path, obj):
    """Write JSON through a temporary file and os.replace, so a killed job never leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=json_default)
    os.replace(tmp, path)


def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def host_rss_peak_gb():
    """Peak host RSS of this process since it started (all runs so far); ru_maxrss is KiB on Linux."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


class RunRecord:
    """log.json of one run: RunLog's stages and events, saved after each of them (status "running"
    until the run ends), so a run that is killed or hangs still leaves a log of how far it got.
    Every stage also records the process's peak host RSS at its end (host_rss_peak_gb)."""

    def __init__(self, log, path):
        self.log, self.path = log, path
        self.runlog = RunLog(log, code_paths=CODE_PATHS)
        self.save()

    def save(self):
        write_json(self.path, self.log)

    @contextlib.contextmanager
    def stage(self, name, **fields):
        try:
            with self.runlog.stage(name, **fields) as entry:
                try:
                    yield entry
                finally:
                    entry["host_rss_peak_gb"] = host_rss_peak_gb()
        finally:
            self.save()

    def event(self, kind, message="", **fields):
        entry = self.runlog.event(kind, message, **fields)
        self.save()
        return entry

    def finish(self, run_dir):
        """After the result files: GPU trace, output sizes, wall time and host RSS, then the final save."""
        self.log["host_rss_peak_gb"] = host_rss_peak_gb()
        self.runlog.finish(run_dir)
        self.save()


def summary_row(log):
    return {k: v for k, v in log.items() if k not in SUMMARY_SKIP}


def merge_summary(path, rows):
    """Write summary.json: the rows already there in their order, those of this invocation
    replacing the ones with the same clip and mode, new ones at the end."""
    current = {(r["clip"], r["mode"]): r for r in rows}
    old = read_json(path, [])
    merged, seen = [], set()
    for r in (old if isinstance(old, list) else []) + rows:
        key = (r.get("clip"), r.get("mode"))
        if key not in seen:
            seen.add(key)
            merged.append(current.get(key, r))
    write_json(path, merged)


def grid_queries(t, nx, ny, W, H, margin=8):
    xs = np.linspace(margin, W - 1 - margin, nx)
    ys = np.linspace(margin, H - 1 - margin, ny)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([np.full(gx.size, t), gx.ravel(), gy.ravel()], 1).astype(np.float32)


def make_queries(T, W, H):
    q = [grid_queries(0, *CFG["grid"], W, H)]
    # Hands enter after frame 0, so add coarser grids at later frames.
    for frac in CFG["extra_query_fracs"]:
        t = int(round(frac * (T - 1)))
        if 0 < t < T:
            q.append(grid_queries(t, *CFG["extra_grid"], W, H))
    return np.concatenate(q, 0)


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


def to_np(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


class FrontModel:
    """SpatialTrackerV2 front model (VGGT4Track), loaded on first use and kept on the CPU between
    passes. The pass for the current clip is cached, so rgb and rgb_static share it."""

    def __init__(self):
        self.net = None
        self.key = None
        self.out = None

    def __call__(self, clip, video, sub):
        """(outputs, inference seconds, cached) of the pass over these frames."""
        # Box modes pass frames of different sizes; preprocess_image still resizes them to 518 wide.
        key = (clip, sub, tuple(video.shape))
        if self.key == key:
            return self.out, 0.0, True
        self.key, self.out = None, None
        if self.net is None:
            self.net = VGGT4Track.from_pretrained("Yuxihenry/SpatialTrackerV2_Front")
            self.net.eval()
        t0 = time.time()
        vt = preprocess_image(video)[None]
        try:
            self.net.to("cuda")
            with torch.no_grad(), torch.amp.autocast(**AMP):
                pred = self.net(vt.cuda() / 255)
            # same post-processing as the official inference.py (RGB branch)
            out = dict(
                video=vt.squeeze(0),
                extrs=to_np(pred["poses_pred"].squeeze()),
                intrs=to_np(pred["intrs"].squeeze()),
                depth=to_np(pred["points_map"][..., 2].squeeze()),
                unc=to_np(pred["unc_metric"].squeeze()) > 0.5,
            )
            del pred
        finally:
            self.net.to("cpu")
            torch.cuda.empty_cache()
        self.key, self.out = key, out
        return out, time.time() - t0, False


def mode_size(mode, clip):
    """(width, height) of the frames a mode loads; None for a box crop at the recorded resolution.
    A resized box mode scales the clip's box (BOXES) to its long side with both sides a multiple of
    the tracker's stride (box_model_size, as every method does with its own multiple)."""
    m = MODES[mode]
    if m.get("long_side"):
        x0, y0, x1, y1 = BOXES[clip]
        return box_model_size((x1 - x0, y1 - y0), m["long_side"], m["multiple"])
    if m.get("box"):
        return None
    return CFG["frame_w"], CFG["frame_h"]


def set_resolution(model, mode, size):
    """Depth-stage and tracker resolutions for a mode: the official values, except in a box mode.
    A box mode uses its frame size (W, H), the box or the resized box, for the tracker and the
    shorter side for the depth stage, so the tracker does not resize the frames again."""
    if MODES[mode].get("box"):
        W, H = size
        depth, track = min(W, H) // 14 * 14, (H, W)
    else:
        depth, track = OFFICIAL_RES["depth"], OFFICIAL_RES["track"]
    model.spatrack.resolution = depth
    model.spatrack.Track3D.model_resolution = tuple(track)
    return dict(depth=model.spatrack.resolution, track=list(model.spatrack.Track3D.model_resolution))


def front_to_frames(f, W, H):
    """Front-model depth, confidence and intrinsics (518 wide) mapped to W x H tracker frames."""
    h, w = f["depth"].shape[-2:]
    depth = F.interpolate(torch.from_numpy(f["depth"]).float()[:, None], size=(H, W), mode="nearest")
    unc = F.interpolate(torch.from_numpy(f["unc"]).float()[:, None], size=(H, W), mode="nearest")
    intrs = f["intrs"].copy()
    intrs[:, 0, :] *= W / w  # scale the fx and cx rows as SpaTrack.forward does for its resizes
    intrs[:, 1, :] *= H / h
    return depth[:, 0].numpy(), unc[:, 0].numpy() > 0.5, intrs


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def track_in_chunks(model, video, queries, kwargs, chunk, min_chunk, rec, drop_frames=True):
    """Track a dense query set in chunks that share their support points and camera estimate.

    SpaTrack draws its camera support points with torch.randint, so every chunk is seeded the
    same way. Each chunk's tracks go to world coordinates with that chunk's cameras and are
    stored relative to the first chunk's cameras. The chunk size halves on GPU out-of-memory
    down to min_chunk; past that the error goes to main(), which drops frames (drop_frames) or
    ends the run as out of memory. Every chunk is a stage and an event in log.json (size,
    seconds, camera difference to chunk 1, time left).

    The torch peak is reset before each chunk attempt, so each chunk's stage and event show that
    chunk's own peak and a failed attempt does not inflate the later ones. The peaks of the attempt
    up to here (frames, front model) and of the kept chunks give track_peak_gb; failed chunk attempts
    give failed_chunk_peak_gb. main() takes the run-level peak_gb as the maximum of both.
    """
    first, parts, start, pose_diff = None, [], 0, 0.0
    n_oom, busy_s = 0, 0.0
    kept_peak, failed_peak = torch.cuda.max_memory_allocated(), 0  # bytes, since this attempt's reset
    rec.event("chunk_plan", f"{len(queries)} queries in chunks of {chunk}, halved on GPU out-of-memory "
              f"down to {min_chunk}", queries=len(queries), chunk=chunk, min_chunk=min_chunk,
              chunks=-(-len(queries) // chunk))
    while start < len(queries):
        n = min(chunk, len(queries) - start)
        torch.cuda.reset_peak_memory_stats()
        t0, oom = time.time(), None
        try:
            with rec.stage("track_chunk", index=len(parts), start=start, queries=n):
                seed_all(0)
                with torch.amp.autocast(**AMP):
                    out = model.forward(video, queries=queries[start:start + n], **kwargs)
                out = [x.detach().float().cpu() if torch.is_tensor(x) else x for x in out]
        except torch.cuda.OutOfMemoryError as e:
            if chunk <= min_chunk:
                then = "main() retries with fewer frames" if drop_frames else "the run ends; it never drops frames"
                rec.event("oom_fallback", f"query chunk {chunk} ran out of GPU memory and is the smallest "
                          f"allowed; passing the error on ({then})",
                          tried=chunk, start=start, error=str(e)[:400], next=None)
                raise
            oom = str(e)[:400]
        if oom is not None:
            failed_peak = max(failed_peak, torch.cuda.max_memory_allocated())
            torch.cuda.empty_cache()  # out of the except block, so the failed attempt's tensors are gone
            n_oom += 1
            rec.event("oom_fallback", f"query chunk {chunk} ran out of GPU memory; retrying with {chunk // 2}",
                      tried=chunk, start=start, error=oom, next=chunk // 2)
            chunk //= 2
            continue
        chunk_peak = torch.cuda.max_memory_allocated()
        kept_peak = max(kept_peak, chunk_peak)
        c2w, track3d = out[0], out[4][..., :3]
        world = torch.einsum("tij,tnj->tni", c2w[:, :3, :3], track3d) + c2w[:, :3, 3][:, None]
        diff = 0.0
        if first is None:
            first = out
        else:
            diff = float((c2w - first[0]).abs().max())
            pose_diff = max(pose_diff, diff)
        parts.append((world, out[5], out[6], out[7]))
        start += n
        seconds = time.time() - t0
        busy_s += seconds
        left_min = busy_s / start * (len(queries) - start) / 60
        rec.event("chunk", f"queries {start}/{len(queries)} (chunk {n}, {seconds:.1f} s, about "
                  f"{left_min:.0f} min left)", index=len(parts) - 1, queries=n, done=start,
                  total=len(queries), seconds=round(seconds, 1), pose_diff=round(diff, 6),
                  left_min=round(left_min, 1), chunk_peak_gb=round(chunk_peak / 2**30, 2))
    world, track2d, vis, conf = (torch.cat(p, 1) for p in zip(*parts))
    w2c = torch.linalg.inv(first[0])
    track3d = torch.einsum("tij,tnj->tni", w2c[:, :3, :3], world) + w2c[:, :3, 3][:, None]
    c2w, intrs_o, point_map, conf_depth, _, _, _, _, video_o = first
    out = (c2w, intrs_o, point_map, conf_depth, track3d, track2d, vis, conf, video_o)
    return out, dict(query_chunk=chunk, chunks=len(parts), max_chunk_pose_diff=pose_diff,
                     chunk_oom_fallbacks=n_oom, track_peak_gb=round(kept_peak / 2**30, 2),
                     failed_chunk_peak_gb=round(failed_peak / 2**30, 2) if n_oom else None)


def resized_box_queries(d, ref, sub, m):
    """Queries of a resized box mode, in model pixels (d["size"]).

    The points are every query_step recorded box pixels at the reference query
    frames `ref` (indices into the loaded frames), here only every query_subsample-th row and
    column of that grid. They are moved to model pixels with resize_points and stay fractional
    (the tracker samples its features bilinearly at the query), so each saved query maps back to
    exactly the requested recorded pixel. With 1 of every `sub` frames kept (the out-of-memory
    fallback in main()), each query frame becomes the nearest kept frame.
    """
    T = len(d["frame_idx"][::sub])
    frames = [min(int(t / sub + 0.5), T - 1) for t in ref]
    step, every = m["query_step"], m["query_subsample"]
    grid = dense_queries(T, d["box_size"], step, frames=frames)
    k = (grid[:, 1:] - step // 2) / step  # column and row of each point in the step grid
    grid = grid[(k % every == 0).all(axis=1)]
    grid[:, 1:] = resize_points(grid[:, 1:], d["box_size"], d["size"])
    return grid


def low_confidence_share(unc, queries, size):
    """Share of queries on pixels with depth confidence below 0.5: about the ones the official
    full_point=False filter would drop (keep_every_query tracks them all). unc is (T, [1,] h, w)
    for frames of size=(W, H); the queries are in those frames' pixels."""
    unc = np.asarray(unc)
    unc = unc.reshape(len(unc), *unc.shape[-2:])
    h, w = unc.shape[1:]
    t = queries[:, 0].astype(int)
    x = np.clip(np.rint((queries[:, 1] + 0.5) * w / size[0] - 0.5).astype(int), 0, w - 1)
    y = np.clip(np.rint((queries[:, 2] + 0.5) * h / size[1] - 0.5).astype(int), 0, h - 1)
    return round(float((unc[t, y, x] < 0.5).mean()), 4)


def log_queries(rec, m, d, sub, W, H, queries, ref, unc):
    """log.json's model_input (what the tracker gets) and events about the queries.

    Sizes are relative to the source pixels: the recorded box for box modes, else the recorded
    full frame. `ref` are the query frames of a full-length run; they differ from the ones used
    only after the out-of-memory fallback dropped frames, which is logged as a warning.
    """
    frame_idx = d["frame_idx"][::sub]
    src = d.get("box_size") or d["orig_size"]
    frames, counts = np.unique(queries[:, 0].astype(int), return_counts=True)
    numbers = [int(frame_idx[t]) for t in frames]
    aspect = ((W / H) / (src[0] / src[1]) - 1) * 100
    rec.log["model_input"] = dict(
        width=int(W), height=int(H), multiple=m.get("multiple"), source_size=[int(v) for v in src],
        aspect_change_percent=round(aspect, 3), scale_x=round(W / src[0], 6), scale_y=round(H / src[1], 6),
        box=list(d["box"]) if "box" in d else None, box_size=list(d["box_size"]) if "box" in d else None,
        frames=int(len(frame_idx)), fps=round(d["fps"] / sub, 3), subsample=sub,
        query_frames=[int(t) for t in frames], query_frame_numbers=numbers,
        query_step=m.get("query_step"), query_subsample=m.get("query_subsample", 1 if m.get("query_step") else None),
        queries=int(len(queries)))
    if "all_pixels" in m:
        rec.log["model_input"]["all_pixels"] = m["all_pixels"]
    rec.event("model_input", f"tracker gets {len(frame_idx)} frames of {W}x{H} from {src[0]}x{src[1]} source "
              f"pixels (aspect change {aspect:+.2f}%)", width=int(W), height=int(H))
    per_frame = {str(n): int(c) for n, c in zip(numbers, counts)}
    rec.event("queries", f"{len(queries)} queries; per query frame (Stray frame number: count) {per_frame}",
              per_query_frame=per_frame, low_confidence_share=low_confidence_share(unc, queries, (W, H)))
    ref_numbers = [int(n) for n in d["frame_idx"][ref]]
    if numbers != ref_numbers:
        rec.event("query_frames_moved", f"WARNING: query frames {numbers} differ from the reference "
                  f"{ref_numbers} because only 1 of every {sub} frames was kept; these queries are not the "
                  "other runs' queries", reference=ref_numbers, used=numbers)


def run_one(clip, mode, d, model, front, rec, sub=1):
    m = MODES[mode]
    video = torch.from_numpy(d["video"][::sub]).permute(0, 3, 1, 2).float()  # T,3,H,W in 0..255
    T = video.shape[0]
    front_s = 0.0
    if m["depth"] == "lidar":
        with rec.stage("depth_camera", source="lidar", frames=T, min_conf=CFG["lidar_min_conf"]):
            depth = d["depth"][::sub].astype(np.float32)
            intrs = d["intrinsics"][::sub].astype(np.float32)
            unc = (d["conf"][::sub] >= CFG["lidar_min_conf"]).astype(np.float32)
            extrs = None
    else:
        with rec.stage("front_model", frames=T, input_size=[int(video.shape[3]), int(video.shape[2])]) as st:
            f, front_s, cached = front(clip, video, sub)
            st.update(cached=cached, inference_s=round(front_s, 1),
                      front_size=[int(f["video"].shape[-1]), int(f["video"].shape[-2])])
        extrs = f["extrs"].copy()
        if m.get("dense"):
            # The tracker keeps the loaded frames (the box or the resized box); depth and cameras
            # come from the 518-wide pass.
            depth, unc, intrs = front_to_frames(f, video.shape[3], video.shape[2])
        else:
            # copies, so the cached front-model pass stays unchanged for the next setting
            video, depth, intrs = f["video"].clone(), f["depth"].copy(), f["intrs"].copy()
            unc = f["unc"].copy()
    if m["camera"] == "identity":
        extrs = np.repeat(np.eye(4, dtype=np.float32)[None], T, 0)
    _, _, H, W = video.shape

    kwargs = dict(depth=depth, intrs=intrs, extrs=extrs, fps=1, full_point=False, iters_track=4,
                  query_no_BA=True, fixed_cam=m["fixed_cam"], stage=1, unc_metric=unc,
                  support_frame=T - 1, replace_ratio=m["replace_ratio"])
    if m.get("box") and (W, H) != tuple(d["size"]):
        # box modes track the loaded frames as they are (the box or the resized box), never resized again
        raise ValueError(f"tracker frames {W}x{H} differ from the loaded model size {d['size']}")
    if m.get("long_side"):
        ref = reference_query_frames(os.path.join(CFG["data_dir"], clip), d["frame_idx"])
        queries = resized_box_queries(d, ref, sub, m)
    else:
        # the frames make_queries and dense_queries use (a mode's own query_frames, else query_frames())
        ref = m.get("query_frames", query_frames(len(d["frame_idx"])))
        queries = (dense_queries(T, (W, H), m["query_step"], frames=m.get("query_frames")) if m.get("dense")
                   else make_queries(T, W, H))
    log_queries(rec, m, d, sub, W, H, queries, ref, unc)
    chunks = {}
    if m.get("dense"):
        out, chunks = track_in_chunks(model, video, queries, kwargs, m["query_chunk"],
                                      m["min_query_chunk"], rec,
                                      drop_frames=m.get("drop_frames_on_oom", True))
    else:
        with rec.stage("track", queries=len(queries), frames=T):
            with torch.amp.autocast(**AMP):
                out = model.forward(video, queries=queries, **kwargs)
    c2w, intrs_o, point_map, conf_depth, track3d, track2d, vis, conf, video_o = out
    return dict(queries=queries, c2w=c2w.float(), intrs=intrs_o.float(), point_map=point_map.float(),
                conf_depth=conf_depth.float(), track3d=track3d.float(), track2d=track2d.float(),
                vis=vis.float(), conf=conf.float(), video=video_o.float(), sub=sub, T=T, H=H, W=W,
                front_s=front_s, chunks=chunks)


def saved_track_statistics(saved):
    """track_statistics of the arrays as saved, in recorded full-frame pixels (orig_size): the
    queries of a run on resized frames are moved there like its tracks2d_orig."""
    size = tuple(int(v) for v in saved["size"])
    orig = tuple(int(v) for v in saved["orig_size"])
    queries = np.array(saved["queries"], np.float32, copy=True)
    if size != orig:
        queries[:, 1:] = resize_points(queries[:, 1:], size, orig)
    return track_statistics(queries, saved["tracks2d_orig"], saved["vis"], orig, tracks3d=saved["tracks3d_cam"])


def save_outputs(clip, mode, d, r, out_dir, rec):
    dense = MODES[mode].get("dense", False)
    W, H = r["W"], r["H"]
    frame_idx = d["frame_idx"][::r["sub"]]
    fps = d["fps"] / r["sub"]
    with rec.stage("project_tracks", box=list(d["box"]) if "box" in d else None, model_size=[W, H]):
        c2w = r["c2w"].cpu()
        tr3 = r["track3d"][..., :3].cpu()
        world = (torch.einsum("tij,tnj->tni", c2w[:, :3, :3], tr3) + c2w[:, :3, 3][:, None]).numpy()
        tr2 = to_np(r["track2d"])
        vis = to_np(r["vis"])[..., 0]
        conf = to_np(r["conf"])[..., 0]
        ow, oh = d["orig_size"]
        tr2_orig = np.stack([(tr2[..., 0] + 0.5) * ow / W - 0.5, (tr2[..., 1] + 0.5) * oh / H - 0.5], -1)
        tracks = dict(
            queries=r["queries"], tracks2d=tr2[..., :2], tracks2d_orig=tr2_orig, track_depth=tr2[..., 2],
            tracks3d_cam=to_np(tr3), tracks3d_world=world, vis=vis, conf=conf,
            c2w=to_np(c2w), intrinsics=to_np(r["intrs"]), frame_idx=frame_idx,
            timestamps=d["timestamps"][::r["sub"]], fps=np.float32(fps), size=np.array([W, H]),
            orig_size=np.array(d["orig_size"]), mode=mode, settings=json.dumps(MODES[mode]))
        if "box" in d:
            # Model pixels so far (orig_size is the recorded box, so tr2_orig is in box pixels):
            # crop_to_full_frame moves queries, tracks2d and intrinsics from the model size to the
            # box and then to the full frame, and rebuilds tracks2d_orig from tracks2d. For the box
            # at the recorded resolution model_size is the box size and this is the plain shift.
            tracks = crop_to_full_frame(tracks, d["box"], d["full_size"], model_size=(W, H))
        saved = compact_tracks(tracks) if dense else tracks
    with rec.stage("write", file="tracks.npz", tracks=int(len(saved["queries"]))) as st:
        np.savez_compressed(os.path.join(out_dir, "tracks.npz"), **saved)
        st["bytes"] = os.path.getsize(os.path.join(out_dir, "tracks.npz"))
    with rec.stage("track_statistics"):
        rec.log["track_stats"] = saved_track_statistics(saved)

    # tapip3d format (same fields and 336px resizing as the official inference.py). It stays in
    # the model's pixels: its intrinsics belong to its own depth and video, whatever their size.
    with rec.stage("write", file="result.npz") as st:
        video = r["video"]
        point_map, conf_depth, intrs = r["point_map"], r["conf_depth"], r["intrs"].clone()
        scale = min(336 / H, 336 / W)
        if scale < 1:
            size = (int(H * scale), int(W * scale))
            video = F.interpolate(video, size=size, mode="bilinear", align_corners=False)
            point_map = F.interpolate(point_map, size=size, mode="nearest")
            conf_depth = F.interpolate(conf_depth[:, None], size=size, mode="nearest")[:, 0]
            intrs[:, :2, :] *= scale
        depth_save = point_map[:, 2].clone()
        depth_save[conf_depth < 0.5] = 0
        res_path = os.path.join(out_dir, "result.npz")
        # Dense runs keep their tracks in tracks.npz only, so result.npz stays small.
        track_arrays = {} if dense else dict(coords=world.astype(np.float32), visibs=to_np(r["vis"]))
        np.savez_compressed(
            res_path, extrinsics=np.linalg.inv(to_np(c2w)), intrinsics=to_np(intrs), depths=to_np(depth_save),
            video=(to_np(video) / 255).astype(np.float16), unc_metric=to_np(conf_depth), **track_arrays)
        st["bytes"] = os.path.getsize(res_path)

    warnings = []
    if CFG["make_overlay"]:
        ids = overlay_subset(len(r["queries"]))  # every track of a sparse run
        try:
            # drawn on the frames the tracker saw, in their pixels (the resized box for those modes)
            with rec.stage("write", file="overlay.mp4", tracks=int(len(ids)), size=[W, H]) as st:
                frames = np.clip(to_np(r["video"]).transpose(0, 2, 3, 1), 0, 255).astype(np.uint8)
                write_overlay(frames, tr2[:, ids, :2], vis[:, ids], r["queries"][ids],
                              os.path.join(out_dir, "overlay.mp4"), fps)
                st["bytes"] = os.path.getsize(os.path.join(out_dir, "overlay.mp4"))
        except Exception as e:
            warnings.append(f"overlay failed: {e!r}")
    if dense:
        warnings.append("viz.html skipped for the dense query set; overlay.mp4 shows 2,000 tracks")
    elif CFG["make_html"]:
        try:
            with rec.stage("write", file="viz.html") as st:
                subprocess.run([sys.executable, "tapip3d_viz.py", res_path, "--static-html",
                                os.path.join(out_dir, "viz.html"), "--width", "256", "--height", "192",
                                "--fps", str(max(1, round(fps)))], check=True, cwd=CFG["repo_dir"])
                st["bytes"] = os.path.getsize(os.path.join(out_dir, "viz.html"))
        except Exception as e:
            warnings.append(f"viz.html failed: {e!r}")
    for w in warnings:
        rec.event("warning", w)
    return len(frame_idx), fps, warnings


def print_summary(rows):
    print(f"\n{'clip':11s} {'mode':16s} {'status':7s} {'frames':>6s} {'fps':>5s} {'infer_s':>8s} "
          f"{'peak_gb':>7s}  note")
    for r in rows:
        note = r.get("error") or "; ".join(r.get("warnings") or [])
        print(f"{r['clip']:11s} {r['mode']:16s} {r.get('status', ''):7s} {str(r.get('frames', '')):>6s} "
              f"{str(r.get('fps', '')):>5s} {str(r.get('infer_s', '')):>8s} {str(r.get('peak_gb', '')):>7s}  "
              f"{note[:80]}")


def main():
    for name, m in MODES.items():
        if "long_side" in m and box_mode(name) != dict(long_side=m["long_side"], fps=m["fps"]):
            raise ValueError(f"MODES[{name!r}]: long_side and fps disagree with the mode name (box_mode)")
    gpu = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {gpu} ({gpu_gb:.0f} GB)")
    if gpu_gb < 60:
        print("Note: on a GPU with less than about 60 GB, the rgb setting may run out of memory on "
              "long clips and fall back to fewer frames (see the warnings in the summary).")
    t_load = time.time()
    model = Predictor.from_pretrained("Yuxihenry/SpatialTrackerV2-Offline")
    model.spatrack.track_num = CFG["vo_points"]
    model.eval()
    model.to("cuda")
    OFFICIAL_RES.update(depth=model.spatrack.resolution,
                        track=tuple(model.spatrack.Track3D.model_resolution))
    print(f"Official resolutions: depth stage {OFFICIAL_RES['depth']}, tracker {OFFICIAL_RES['track']}")
    # Loaded once for all runs, before any run's log starts, so every log.json gets it as a field.
    model_load = dict(checkpoint="Yuxihenry/SpatialTrackerV2-Offline", seconds=round(time.time() - t_load, 1),
                      official_resolutions=dict(depth=OFFICIAL_RES["depth"], track=list(OFFICIAL_RES["track"])))
    front = FrontModel()

    jobs = [(clip, mode) for clip in CFG["clips"] for mode in CFG["modes"]
            if not MODES[mode].get("box") or has_crop(os.path.join(CFG["data_dir"], clip))]
    for clip in CFG["clips"]:
        for mode in CFG["modes"]:
            if (clip, mode) not in jobs:
                print(f"{clip}/{mode}: no box crop for this clip (common/export_crops.py), skipped")
    os.makedirs(CFG["out_dir"], exist_ok=True)
    summary_path = os.path.join(CFG["out_dir"], "summary.json")
    rows, t_start, n_new = [], time.time(), 0
    d, d_clip = None, None
    # (clip, loaded video shape) -> (frame step, mode that set it): the front model ran out of GPU
    # memory on these frames at every smaller step, so later runs on the same frames start there.
    # Only a front_model out-of-memory sets it; a tracker one depends on the mode and stays with its run.
    front_sub = {}
    for i, (clip, mode) in enumerate(jobs, 1):
        tag = f"[{i}/{len(jobs)}] {clip}/{mode}"
        out_dir = os.path.join(CFG["out_dir"], clip, mode)
        log_path = os.path.join(out_dir, "log.json")
        old = read_json(log_path, {})
        if old.get("status") == "ok":
            missing = [f for f in ("tracks.npz", "result.npz") if not os.path.exists(os.path.join(out_dir, f))]
            if old.get("config", {}).get("query_filter") != RUN_CONFIG["query_filter"]:
                print(f"{tag}: finished before keep_every_query (its tracks do not belong to their queries), "
                      "running it again")
            elif missing:
                print(f"{tag}: log.json says ok but {', '.join(missing)} is missing, running it again")
            else:
                print(f"{tag}: already done, skipped")
                rows.append(summary_row(old))
                continue
        os.makedirs(out_dir, exist_ok=True)
        m = MODES[mode]
        drop_frames = m.get("drop_frames_on_oom", True)
        log = dict(clip=clip, mode=mode, gpu=gpu, settings=m, config=RUN_CONFIG,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), status="running", model_load=model_load)
        torch.cuda.reset_peak_memory_stats()  # so this run's stages do not show the previous run's peak
        rec = RunRecord(log, log_path)
        try:
            box = bool(m.get("box"))
            size, fps = mode_size(mode, clip), m.get("fps", CFG["target_fps"])
            if d_clip != (clip, size, box, fps):
                d, d_clip = None, None
                with rec.stage("load_clip", fps=fps, max_frames=CFG["max_frames"], size=size, crop=box) as st:
                    d = load_clip(os.path.join(CFG["data_dir"], clip), fps=fps,
                                  max_frames=CFG["max_frames"], size=size, crop=box)
                    st.update(frames=len(d["frame_idx"]), loaded_size=list(d["size"]),
                              box=list(d["box"]) if box else None, box_size=list(d["box_size"]) if box else None)
                d_clip = (clip, size, box, fps)
                print(f"[data] {clip}: {len(d['frame_idx'])} frames at {d['fps']:.1f} fps, "
                      f"{d['size'][0]}x{d['size'][1]}" + (f", box {d['box']}" if box else ""))
            else:
                rec.event("load_clip", "frames of the previous run reused", frames=len(d["frame_idx"]),
                          size=list(d["size"]))
            if m.get("long_side") and tuple(d["box"]) != tuple(BOXES[clip]):
                raise ValueError(f"crop.npz box {d['box']} differs from BOXES[{clip!r}] {BOXES[clip]}, "
                                 "which sized the model input")
            log["resolutions"] = set_resolution(model, mode, d["size"])
            rec.event("resolutions", f"depth stage {log['resolutions']['depth']}, tracker (H, W) "
                      f"{tuple(log['resolutions']['track'])}", **log["resolutions"])
            if box:
                log["box"] = list(d["box"])
        except Exception as e:
            log.update(status="error", error=f"could not load the clip: {e!r}", traceback=traceback.format_exc())
            d, d_clip = None, None

        sub, front_key, set_by = 1, None, None
        if d is not None and m["depth"] == "front":
            front_key = (clip, tuple(d["video"].shape))
            if front_key in front_sub and not drop_frames:
                rec.event("frame_step_not_inherited", f"the front model ran out of GPU memory on these frames in "
                          f"{clip}/{front_sub[front_key][1]}; this mode never drops frames, so it tries them all",
                          set_by=f"{clip}/{front_sub[front_key][1]}")
            elif front_key in front_sub:
                sub, set_by = front_sub[front_key]
                rec.event("frame_step_inherited", f"WARNING: starting at 1 of every {sub} frames because the "
                          f"front model ran out of GPU memory on these frames in {clip}/{set_by}; the query "
                          "frames move, so this run is not comparable to the other runs",
                          subsample=sub, set_by=f"{clip}/{set_by}")
        start_sub = sub
        while d is not None:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            try:
                r = run_one(clip, mode, d, model, front, rec, sub)
                infer_s = time.time() - t0
                n_frames, fps, warnings = save_outputs(clip, mode, d, r, out_dir, rec)
                if sub > 1:
                    why = []
                    if start_sub > 1:
                        why.append(f"started at 1 of every {start_sub} frames because the front model ran out "
                                   f"of GPU memory on these frames in {clip}/{set_by}")
                    if sub > start_sub:
                        why.append("out of GPU memory at full length" if start_sub == 1 else
                                   f"out of GPU memory at 1 of every {start_sub} frames")
                    warnings.append(f"{'; '.join(why)}; kept 1 of every {sub} frames ({fps:.1f} fps)")
                # Run-level peak of this attempt: track_in_chunks resets the peak per chunk and
                # returns the earlier and failed-chunk peaks; peak_kept_gb leaves out failed chunks.
                ch = r["chunks"]
                kept_gb = max(torch.cuda.max_memory_allocated() / 2**30, ch.get("track_peak_gb", 0.0))
                peak_gb = max(kept_gb, ch.get("failed_chunk_peak_gb") or 0.0)
                log.update(status="ok", frames=n_frames, fps=round(fps, 2), subsample=sub,
                           queries=int(len(r["queries"])), front_s=round(r["front_s"], 1),
                           infer_s=round(infer_s, 1), total_s=round(time.time() - t0, 1),
                           peak_gb=round(peak_gb, 1), warnings=warnings, **ch)
                if ch:
                    log["peak_kept_gb"] = round(kept_gb, 1)
                del r
                break
            except torch.cuda.OutOfMemoryError as e:
                # The event keeps the failed attempt's torch peak (for a dense mode, that of its
                # last chunk, the one that failed); the next attempt resets it.
                last = log["stages"][-1] if log.get("stages") else {}
                front_oom = front_key is not None and last.get("name") == "front_model" and not last.get("ok")
                if not drop_frames:
                    # Peaks of this single attempt: each stage's own (reset per chunk) and the last one's.
                    peak_gb = max([s.get("torch_peak_so_far_gb") or 0.0 for s in log["stages"]]
                                  + [torch.cuda.max_memory_allocated() / 2**30])
                    where = str(last.get("name")) + (f" ({last['queries']} queries)" if "queries" in last else "")
                    rec.event("oom_fallback", f"out of GPU memory in stage {where}; this mode never drops "
                              "frames, so the run ends here", failed_stage=last.get("name"),
                              failed_queries=last.get("queries"), subsample=sub, error=str(e)[:400], next=None)
                    log.update(status="oom", peak_gb=round(peak_gb, 1),
                               error=f"out of GPU memory in stage {where} with all frames (this mode never "
                                     f"drops frames): {str(e)[:200]}")
                    break
                if sub >= 4:
                    rec.event("oom_fallback", "out of GPU memory even at 1 of every 4 frames; giving up",
                              subsample=sub, error=str(e)[:400], next=None)
                    log.update(status="oom", error="out of GPU memory even at 1/4 of the frames")
                    break
                sub *= 2
                if front_oom:  # later runs on these frames would hit the same front-model limit
                    front_sub[front_key] = (sub, mode)
                rec.event("frame_drop_fallback", f"WARNING: out of GPU memory with 1 of every {sub // 2} frames; "
                          f"retrying with 1 of every {sub}, which changes the frames and moves the query "
                          "frames, so this run is not comparable to the other runs",
                          tried_subsample=sub // 2, next_subsample=sub, failed_stage=last.get("name"),
                          error=str(e)[:400])
                print(f"{tag}: WARNING out of GPU memory, retrying with 1 of every {sub} frames "
                      "(the query frames move)", flush=True)
            except Exception as e:  # keep going with the other runs
                log.update(status="error", error=repr(e), traceback=traceback.format_exc())
                break

        rec.finish(out_dir)
        rows.append(summary_row(log))
        merge_summary(summary_path, rows)
        n_new += 1
        elapsed = time.time() - t_start
        left = elapsed / n_new * (len(jobs) - i)
        msg = {k: log.get(k) for k in ("frames", "fps", "queries", "infer_s", "peak_gb", "error")}
        print(f"{tag}: {log['status']} {msg} | {elapsed / 60:.1f} min so far, about {left / 60:.0f} min left")

    print_summary(rows)
    n_ok = sum(r.get("status") == "ok" for r in rows)
    print(f"\nDone: {n_ok} of {len(jobs)} runs ok. Results: {CFG['out_dir']}")
    sys.exit(0 if n_ok == len(jobs) else 1)


if __name__ == "__main__":
    main()

"""Run TrackCraft3R on the shared iPhone queries and write track3d viewer results.

Both modes use load_clip at 10 fps, at most 200 frames, in 512x384 pixels.
rgb runs scripts/preprocess_da3.py with DA3NESTED-GIANT-LARGE and the default
504-pixel upper_bound_resize. rgbd_fixed uses iPhone LiDAR, iPhone intrinsics
and identity poses. scripts/build_user_npz.py packs both with z depth and w2c
extrinsics. It normalizes poses to camera 0 and stores frame 0's intrinsics.
The predictor uses that four-vector. Projection and depth export use the
original per-frame calibration from the corresponding depth source.

MODEL_SETTINGS are WanSceneFlowPredictor arguments from inference_user_video.py
and eval_interleaved.sh: 832x480 stretch, rank-1024 LoRA on attention and FFN,
last scheduler timestep (-1), 12 track latents, 80 m depth cap and 2/98 depth
percentiles. The released predictor enables diagonal conditioning, pixel
deltas, inlier normalization, the visibility decoder and the pointmap encoder.

Each distinct query frame anchors its own suffix. As in eval_worldtrack.py,
the stride is ceil((suffix_length - 1) / 11), at least one. All offsets share
the anchor. Short passes repeat their last frame up to 12 inputs and discard
padded outputs. The predictor samples its dense anchor-camera track map at
integer pixels after stretching the query coordinates. We sample the sigmoid
visibility map at those same pixels and average repeated real-frame votes.

rgb_box512_dense and rgb_box704_dense (optional, clips with a box only: pen, shoelace) resize the
clip's box (BOXES and load_clip(crop=True) in common/track3d_data.py) so that its long side is 512
or 704 pixels, both sides rounded to the model's multiple of 16 (box_model_size): pen 512x304 and
704x416, shoelace 512x480 and 704x656. load_clip does the resize (bicubic, as for every method) and
the predictor is built at that size, so its own stretch, intrinsics scaling and query mapping are
identities. DA3 runs on the resized frames (it works at a 504-pixel long side anyway). The queries
are every 4 recorded box pixels at the reference query frames, moved to model pixels and snapped to
the nearest model pixel center, where the predictor reads its dense track map; the snapped positions
are saved as the queries. crop_to_full_frame(model_size=...) moves queries, 2D tracks and intrinsics
to the full frame; result.npz and overlay.mp4 stay in model pixels, like their video.

rgb_box_all (optional, the same clips) runs on the clip's box at the recorded resolution with frame 0
as the only query frame and every pixel of the recorded box as a query (dense_queries with step 1:
pen 1,171,456, shoelace 1,114,112). The queries are the predictor's own map pixels in row-major
order, so each interleaved pass adds its whole dense track and visibility maps to float32 sums
through a reshape (no gather of a million indices); predict() itself samples only about 1000 probe
queries, which check that it reads the same pixels. World, camera and pixel tracks are computed one
frame at a time, so the transforms' temporaries stay one frame large and every (T, N) array is
float32 (float16 in tracks.npz for the HALF_PRECISION_KEYS). GPU memory stays constant with the number
of queries (the predictor computes the dense map anyway); host memory grows with N x T (about 13
float32 values per track and frame while tracking), and every stage logs the process's peak host RSS.
Reading every pixel includes the box border, which the 4 px grids never read, so in rgb_box_all a
few bad samples must not lose the run: a sample whose anchor-camera point, visibility, world or
camera point or pixel is not finite, or whose camera z is not > 0 (the projection divides by z),
is NaN in every coordinate array with vis and conf 0, and log["non_finite"] counts them (zeros
included). More than NON_FINITE_LIMIT of all samples still raises, and the other modes still
raise on any non-finite sample. The overlay takes the tracks with the fewest bad samples (none
when there are enough) and never draws a bad position, and track_stats computes moving_share,
step_px and off_frame_share_last from each track's finite samples (nan_aware_motion).

Results go to results/<clip>/<mode>/{tracks.npz,result.npz,overlay.mp4,log.json,gpu_trace.csv}.
log.json is rewritten with status "running" after every stage (clip loading, DA3 or LiDAR inputs,
predictor build, each query frame and interleaved pass, each file written), so a killed run still
leaves its log; it also holds events, the environment (common/run_log.py), the model input and
statistics of the saved tracks. summary.json merges each run into the rows already there, by clip
and mode.
"""
import argparse
import collections
import contextlib
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLIPS = ["pour_lid", "pen", "stir", "shoelace", "paper_fold", "shirt_fold"]
FRAME_SIZE = (512, 384)
TARGET_FPS, MAX_FRAMES = 10, 200
TRACK_COMMIT = "21e8fcaf4b6375b3044cead210d5808e1d81760b"
CKPT_REV = "e397c1050bd540062cbd6642ba06a344ca80f116"
DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
DA3_MODEL = "depth-anything/DA3NESTED-GIANT-LARGE"
MODEL_SETTINGS = dict(
    model_id="Wan-AI/Wan2.1-T2V-1.3B", height=480, width=832, resize_mode="stretch",
    lora_rank=1024, lora_target_modules="q,k,v,o,ffn.0,ffn.2", regression_timestep=-1,
    track_latent_length=12, diag_max_depth=80.0, pj_norm_percentile_lo=2.0,
    pj_norm_percentile_hi=98.0, diagonal_condition_row=True, pixel_delta=True,
    pj_norm_inlier=True, predict_vis=True, vis_separate_decoder=True, pj_separate_encoder=True,
)
PASS_FRAMES = MODEL_SETTINGS["track_latent_length"]
# The Wan2.1 pipeline divides height and width by 16 (8x VAE downsampling, 2x2 DiT patches), so a
# resized box gets both sides rounded to this multiple.
MODEL_MULTIPLE = 16
SNAPPED_QUERIES = ("every 4 recorded box pixels at the reference query frames, moved to model pixels "
                   "and snapped to the nearest model pixel center, where the predictor reads its dense "
                   "track map (no interpolation, which would blend object and background tracks at "
                   "edges); the snapped positions are saved as the queries")
ALL_PIXEL_QUERIES = ("every pixel center of the recorded box at frame 0, row-major (y outer, x inner) like "
                     "the predictor's dense track map, which each pass contributes whole (no sampling)")
# rgb_box_all marks up to this share of all (frame, track) samples as bad (NaN, vis and conf 0);
# more means something structural is wrong, and the run raises like the other modes.
NON_FINITE_LIMIT = 0.01
MOVING_PX = 60.0  # track_statistics' moving_px (its default), also used by nan_aware_motion
BAD_SAMPLES = ("a sample with a non-finite anchor-camera point, visibility, world or camera point or pixel, "
               "or a camera z that is not > 0, is NaN in every coordinate array with vis and conf 0 "
               "(log non_finite); more than non_finite_limit of all samples raises")
MODES = {
    "rgb": dict(depth=DA3_MODEL, camera="DA3 per-frame poses and intrinsics",
                scale="DA3 estimated metric scale (meters)", da3_commit=DA3_COMMIT,
                da3_process_res=504),
    "rgbd_fixed": dict(depth="iPhone LiDAR z-depth", camera="iPhone intrinsics, identity poses",
                       scale="LiDAR meters"),
    "rgb_box512_dense": dict(depth=DA3_MODEL, camera="DA3 per-frame poses and intrinsics",
                             scale="DA3 estimated metric scale (meters)", da3_commit=DA3_COMMIT,
                             da3_process_res=504, dense=True, box=True, long_side=512, fps=10,
                             multiple=MODEL_MULTIPLE, query_step=4, query_input=SNAPPED_QUERIES),
    "rgb_box704_dense": dict(depth=DA3_MODEL, camera="DA3 per-frame poses and intrinsics",
                             scale="DA3 estimated metric scale (meters)", da3_commit=DA3_COMMIT,
                             da3_process_res=504, dense=True, box=True, long_side=704, fps=10,
                             multiple=MODEL_MULTIPLE, query_step=4, query_input=SNAPPED_QUERIES),
    # long_side None: the recorded box, not resized (both boxes are multiples of 64).
    "rgb_box_all": dict(depth=DA3_MODEL, camera="DA3 per-frame poses and intrinsics",
                        scale="DA3 estimated metric scale (meters)", da3_commit=DA3_COMMIT,
                        da3_process_res=504, dense=True, box=True, all_pixels=True, long_side=None,
                        fps=TARGET_FPS, query_frames=[0], query_step=1, queries_to_model=ALL_PIXEL_QUERIES,
                        bad_samples=BAD_SAMPLES, non_finite_limit=NON_FINITE_LIMIT),
}
DEFAULT_MODES = ["rgb", "rgbd_fixed"]
# log.json keeps every stage and event; summary.json gets the rest of each log.
SUMMARY_SKIP = ("stages", "events", "environment")
PEAK_NOTE = ("torch peak memory statistics are reset at the start of the predictor build, of each "
             "query frame and of each interleaved pass: peak_gb and the top-level torch_peak_so_far_gb "
             "are the run maximum, the peak_gb of a build, query_frame or pass stage is that section's "
             "peak (a query frame's covers all its passes), and torch_peak_so_far_gb in stages and "
             "events counts from the last reset")
HOST_RSS_NOTE = ("host_peak_rss_gb is ru_maxrss of the runner process: its peak resident memory since it "
                 "started, so it includes earlier runs of the same invocation and the predictor build; "
                 "host_rss_gb of a stage is the resident memory at its end (Linux /proc, else null); DA3 "
                 "and build_user_npz.py run in separate processes and are not counted; host_peak_rss_gb.at_exit "
                 "is taken when the run ends, also after an error")


def frame_size(mode, clip=None):
    """(width, height) of the frames a mode gives the predictor. A box mode uses the clip's box at
    the recorded resolution, or resized to the mode's long_side (box_model_size)."""
    if MODES[mode].get("box"):
        from track3d_data import BOXES, box_model_size

        x0, y0, x1, y1 = BOXES[clip]
        return box_model_size((x1 - x0, y1 - y0), MODES[mode].get("long_side"), MODEL_MULTIPLE)
    return FRAME_SIZE


def model_settings(mode, clip=None):
    """WanSceneFlowPredictor arguments: the official ones above, in a box mode with its frame size
    as the model size, so that predict() does not resize the frames again."""
    if not MODES[mode].get("box"):
        return dict(MODEL_SETTINGS)
    width, height = frame_size(mode, clip)
    return dict(MODEL_SETTINGS, height=height, width=width)


REF_SIZE = (518, 392)
REF_GRID, REF_EXTRA_FRACS, REF_EXTRA_GRID, REF_MARGIN = (32, 24), (1 / 3, 2 / 3), (16, 12), 8


def parse_args():
    work = Path(os.environ.get("TRACKCRAFT3R_WORK", HERE / "work")).resolve()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", nargs="+", default=CLIPS)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=DEFAULT_MODES)
    p.add_argument("--data-dir", type=Path, default=ROOT / "preprocessed_data")
    p.add_argument("--common-dir", type=Path, default=ROOT / "common")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")
    p.add_argument("--repo-dir", type=Path, default=work / "TrackCraft3r")
    p.add_argument("--ckpt", type=Path, default=work / "checkpoint/model.safetensors")
    p.add_argument("--da3-python", type=Path, default=work / "da3_env/bin/python")
    p.add_argument("--no-overlay", action="store_true")
    args = p.parse_args()
    args.work = work
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.absolute())
    return args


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


def box_queries(clip_dir, clip, step):
    """Queries of a box mode as [t, x, y] in the pixels of load_clip's frames, and snap statistics.

    The requested points are a query every `step` recorded box pixels at the reference query
    frames, the same physical points in every box mode. Each one moves to the model frames
    (resize_points) and snaps to the nearest pixel center: the predictor reads its dense track
    map at integer pixels, and interpolating between pixels would average the object's and the
    background's tracks at the object's edges. The snapped positions are returned (and saved),
    so a track starts at its query; queries that snap to the same pixel stay as duplicate rows.
    """
    from track3d_data import dense_queries, reference_query_frames, resize_points

    box_size, size = tuple(clip["box_size"]), tuple(clip["size"])
    frames = reference_query_frames(clip_dir, clip["frame_idx"])
    requested = dense_queries(len(clip["video"]), box_size, step, frames=frames)
    xy = resize_points(requested[:, 1:], box_size, size)
    queries = requested.copy()
    queries[:, 1] = np.clip(np.rint(xy[:, 0]), 0, size[0] - 1)
    queries[:, 2] = np.clip(np.rint(xy[:, 1]), 0, size[1] - 1)
    moved = np.linalg.norm(resize_points(queries[:, 1:], size, box_size) - requested[:, 1:], axis=1)
    return queries, dict(requested=int(len(requested)), box_size=list(box_size), model_size=list(size),
                         snap_recorded_px=dict(median=round(float(np.median(moved)), 3),
                                               max=round(float(moved.max()), 3)),
                         duplicates=int(len(queries) - len(np.unique(queries, axis=0))))


def all_pixel_queries(mode, clip):
    """Queries of an all-pixel mode: every pixel center of the frames at the mode's query frames.

    The frames must be the recorded box (not resized), so the queries are recorded box pixels and
    the predictor's own map pixels at once. dense_queries with step 1 lists them row-major (y outer,
    x inner), the order of an (H, W) map reshaped to H * W, which predict_anchor relies on (and checks).
    """
    from track3d_data import dense_queries

    size = tuple(int(v) for v in clip["size"])
    if size != tuple(int(v) for v in clip["box_size"]):
        raise ValueError(f"{mode} needs the recorded box, got {size} frames for a {clip['box_size']} box")
    return dense_queries(len(clip["video"]), size, MODES[mode]["query_step"], frames=MODES[mode]["query_frames"])


def mode_queries(mode, clip_dir, clip):
    """A mode's queries in pixels of the frames given to the predictor, and snap statistics
    (None outside the box modes that resize)."""
    if MODES[mode].get("all_pixels"):
        return all_pixel_queries(mode, clip), None
    if MODES[mode].get("box"):
        return box_queries(clip_dir, clip, MODES[mode]["query_step"])
    return make_queries(len(clip["video"]), clip["size"]), None


def finite(value, digits=4):
    """A rounded float for log.json, or None if it is not finite (log.json allows no NaN)."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def offset_stats(diff):
    """Mean and median (dx, dy) of (n, 2) offsets, over the finite rows."""
    diff = np.asarray(diff, np.float64)
    diff = diff[np.isfinite(diff).all(axis=1)]
    if not len(diff):
        return dict(count=0, mean_dx=None, mean_dy=None, median_dx=None, median_dy=None)
    mean, median = diff.mean(axis=0), np.median(diff, axis=0)
    return dict(count=int(len(diff)), mean_dx=finite(mean[0], 3), mean_dy=finite(mean[1], 3),
                median_dx=finite(median[0], 3), median_dy=finite(median[1], 3))


def query_offsets(queries, tracks2d):
    """offset_stats of track minus query point at its query frame, per query frame: the x and y
    parts of track_statistics' query_error_px, to study its constant offset."""
    out = {}
    for t0 in np.unique(queries[:, 0]).astype(int):
        ids = np.flatnonzero(queries[:, 0] == t0)
        out[str(t0)] = offset_stats(np.asarray(tracks2d[t0, ids], np.float64) - queries[ids, 1:])
    return out


def model_input_info(mode, clip, model, queries, snap):
    """log["model_input"]: what the model receives and how it maps to the recorded pixels.

    The source is the recorded box for a box mode and the recorded full frame otherwise; scale_x
    and scale_y are model pixels per source pixel. predictor_resizes tells whether predict()
    stretches the frames it gets (frame_width x frame_height) to the model size.
    """
    width, height = int(model["width"]), int(model["height"])
    source = tuple(int(v) for v in clip["orig_size"])  # load_clip's orig_size is the box for a crop
    frames = sorted(set(queries[:, 0].astype(int).tolist()))
    info = dict(
        width=width, height=height, multiple=MODEL_MULTIPLE,
        aspect_change_percent=round((width / height) / (source[0] / source[1]) * 100 - 100, 3),
        scale_x=round(width / source[0], 6), scale_y=round(height / source[1], 6),
        source_size=list(source), frame_width=int(clip["size"][0]), frame_height=int(clip["size"][1]),
        predictor_resizes=tuple(clip["size"]) != (width, height),
        box=list(clip["box"]) if "box" in clip else None,
        box_size=list(clip["box_size"]) if "box" in clip else None,
        frames=int(len(clip["video"])), fps=round(float(clip["fps"]), 3), stride=int(clip["stride"]),
        query_frames=frames, query_frame_numbers=clip["frame_idx"][frames].tolist(),
        query_step=MODES[mode].get("query_step"), query_subsample=None, queries=int(len(queries)),
        queries_per_query_frame={str(t): int(np.count_nonzero(queries[:, 0] == t)) for t in frames},
    )
    if snap is not None:
        info["snap"] = snap
    if MODES[mode].get("all_pixels"):
        info["all_pixels"] = True
    return info


def interleaved_runs(anchor, stop):
    """Yield 12 absolute frame indices, the number of real (unpadded) entries and the stride."""
    if not 0 <= anchor < stop:
        raise ValueError(f"Empty suffix at frame {anchor} of {stop}")
    stride = max(1, (stop - anchor - 1 + PASS_FRAMES - 2) // (PASS_FRAMES - 1))
    for offset in range(stride):
        # Offset zero already contains the anchor in the official range(0, T, stride).
        first = anchor + (offset or stride)
        real = np.r_[anchor, np.arange(first, stop, stride)]
        yield np.pad(real, (0, PASS_FRAMES - len(real)), mode="edge"), len(real), stride


def host_peak_rss_gb():
    """Peak resident memory of this process so far in GiB (ru_maxrss is KiB on Linux, bytes on macOS)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (2**30 if sys.platform == "darwin" else 2**20), 2)


def host_rss_gb():
    """Resident memory of this process now in GiB, or None without /proc (macOS). The peak alone
    can come from the predictor build, so this shows what the tracks themselves hold."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**30, 2)


class RunProgress:
    """RunLog stages and events that rewrite log.json (status "running") after each one, so a
    killed run still leaves its log. Every stage, a failed one included, records the host RSS
    at its end and the peak so far."""

    def __init__(self, runlog, path):
        self.runlog, self.path = runlog, path
        self.save()

    def save(self):
        write_json(self.path, self.runlog.log)

    @contextlib.contextmanager
    def stage(self, name, **fields):
        with self.runlog.stage(name, **fields) as entry:
            try:
                yield entry
            finally:  # also on an error, e.g. a MemoryError while saving
                try:
                    entry.update(host_rss_gb=host_rss_gb(), host_peak_rss_gb=host_peak_rss_gb())
                except Exception:  # never replace the stage's own error
                    pass
        self.save()

    def event(self, kind, message="", **fields):
        entry = self.runlog.event(kind, message, **fields)
        self.save()
        return entry


class PeakMemory:
    """torch.cuda peak memory per section of a run, keeping the run maximum across the resets.

    start() resets the peak statistics at the start of a section (predictor build, each query
    frame) and step() at the start of each interleaved pass inside a section, so a pass stage
    reads its own peak (current()) while section() still returns the largest since start().
    run_peak() is the largest of the run, the peak_gb the runner always reported.
    """

    def __init__(self, torch):
        self.cuda = torch.cuda
        self.cuda.reset_peak_memory_stats()
        self.run_gb = self.section_gb = 0.0

    def _fold(self):
        """Peak GB since the last reset, folded into the section and run maxima."""
        gb = self.cuda.max_memory_allocated() / 2**30
        self.run_gb = max(self.run_gb, gb)
        self.section_gb = max(self.section_gb, gb)
        return gb

    def start(self):
        """Fold the peak so far into the run maximum, then reset for a new section."""
        self._fold()
        self.section_gb = 0.0
        self.cuda.reset_peak_memory_stats()

    def step(self):
        """Reset for a pass inside the current section, which keeps its maximum."""
        self._fold()
        self.cuda.reset_peak_memory_stats()

    def current(self):
        """Peak GB since the last start() or step(), without resetting."""
        return round(self._fold(), 2)

    def section(self):
        """Peak GB since the last start() (or the creation), across step() resets."""
        self._fold()
        return round(self.section_gb, 2)

    def run_peak(self):
        return round(max(self.run_gb, self.cuda.max_memory_allocated() / 2**30), 2)


def run_command(cmd, tail=20):
    """Run a helper script, echo its output as it comes and return its last `tail` lines."""
    cmd = [str(c) for c in cmd]
    lines = collections.deque(maxlen=tail)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line.rstrip())
    if proc.returncode:
        raise RuntimeError(f"{Path(cmd[1]).name} exited with status {proc.returncode}; last output: "
                           + " | ".join(list(lines)[-5:]))
    return list(lines)


def prepare_input(args, mode, clip, tmp, progress):
    """Pack the exact selected frames with the upstream builder in both modes."""
    import cv2
    from PIL import Image

    T, H, W = clip["video"].shape[:3]
    frames = tmp / "frames"
    frames.mkdir()
    with progress.stage("write_frames", frames=T, width=W, height=H):
        for t, rgb in enumerate(clip["video"]):
            Image.fromarray(rgb).save(frames / f"{t:06d}.png", compress_level=1)

    scripts = args.repo_dir / "scripts"
    if MODES[mode]["depth"] == DA3_MODEL:
        # DA3 resizes the frames itself (upper_bound_resize to a process_res long side); the
        # official script resizes depth and intrinsics back to the frame size.
        with progress.stage("da3", model=DA3_MODEL, process_res=MODES[mode]["da3_process_res"],
                            frames=T, width=W, height=H) as entry:
            output = run_command([args.da3_python, scripts / "preprocess_da3.py", "--frame_dir", frames,
                                  "--output_dir", tmp, "--model_name", DA3_MODEL,
                                  "--process_res", str(MODES[mode]["da3_process_res"])])
            entry.update(depth_shape=list(np.load(tmp / "depth.npy", mmap_mode="r").shape),
                         intrinsics_shape=list(np.load(tmp / "intrinsics.npy", mmap_mode="r").shape),
                         output_tail=output)
    else:
        with progress.stage("lidar_inputs", frames=T, width=W, height=H) as entry:
            np.save(tmp / "depth.npy", clip["depth"])
            np.save(tmp / "intrinsics.npy", clip["intrinsics"])
            identity = np.repeat(np.eye(4, dtype=np.float32)[None], len(clip["video"]), axis=0)
            np.save(tmp / "extrinsics.npy", identity)
            entry["valid_depth_share"] = finite(np.mean(clip["depth"] > 0))

    path = tmp / "input.npz"
    with progress.stage("build_user_npz"):
        run_command([sys.executable, scripts / "build_user_npz.py", "--video_path", frames,
                     "--depth_npy", tmp / "depth.npy", "--intrinsics_npy", tmp / "intrinsics.npy",
                     "--extrinsics_npy", tmp / "extrinsics.npy", "--depth_convention", "z",
                     "--extrinsics_convention", "w2c", "--output_npz", path])
    with progress.stage("read_input_npz") as entry:
        # Only the builder's local JPEG byte array needs pickle. Result archives use plain arrays.
        with np.load(path, allow_pickle=True) as packed:
            images = []
            for jpeg in packed["images_jpeg_bytes"]:
                bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            depth = packed["depth_map"]
            w2c = packed["extrinsics_w2c"]
            model_k = packed["fx_fy_cx_cy"]
        intrinsics = np.load(tmp / "intrinsics.npy")
        if (len(images) != T or depth.shape != (T, H, W) or w2c.shape != (T, 4, 4)
                or intrinsics.shape != (T, 3, 3) or model_k.shape != (4,)):
            raise ValueError("Packed camera, depth or image dimensions disagree with load_clip")
        if (not all(np.isfinite(a).all() for a in (w2c, intrinsics, model_k))
                or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0)):
            raise ValueError("Invalid input camera calibration")
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        entry.update(model_fx_fy_cx_cy=[float(v) for v in model_k], valid_depth_share=finite(np.mean(depth > 0)))
    return images, depth, w2c, model_k, intrinsics


def predict_anchor(predictor, images, depth, w2c, model_k, anchor, xy, progress, peak, all_pixels=False):
    """Average sparse samples in anchor camera space, following eval_worldtrack.py.

    With all_pixels, xy must be every pixel center of the frames in row-major order (checked):
    each pass then adds its whole dense track and visibility maps to float32 sums through a
    reshape of the sums, and predict() samples only a probe subset of xy, which checks that its
    map reads at (int(v), int(u)) are the reshape's pixels. Other modes keep float64 sums.
    """
    length, n = len(images) - anchor, len(xy)
    dtype = np.float32 if all_pixels else np.float64
    xyz_sum = np.zeros((length, n, 3), dtype=dtype)
    vis_sum = np.zeros((length, n), dtype=dtype)
    count = np.zeros(length, dtype=int)
    vis_count = np.zeros(length, dtype=int)
    width, height = images[0].size
    # Frames that already have the model size (box modes) are not resized by
    # predict(), so the queries must reach its dense map unchanged.
    unscaled = (predictor.width, predictor.height) == (width, height)
    sampled = xy
    if all_pixels:
        grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).reshape(-1, 2)
        if not unscaled or not np.array_equal(xy, grid):
            raise ValueError("All-pixel queries are not the model's pixels in row-major order")
        del grid
        # About 1000 queries spread over the map, with all four corners. The reshape below puts
        # query i at map pixel (i // width, i % width), which each pass compares with predict()'s
        # own reads of these queries.
        probe = np.unique(np.r_[np.linspace(0, n - 1, 1024).round().astype(np.int64), width - 1, n - width])
        probe_v, probe_u = np.divmod(probe, width)
        sampled = xy[probe]
        xyz_map = xyz_sum.reshape(length, height, width, 3)  # views: adding to them fills the sums
        vis_map = vis_sum.reshape(length, height, width)
    dummy_vis = np.ones((PASS_FRAMES, len(sampled)), dtype=bool)  # unused input in predict()
    for k, (ids, real_len, stride) in enumerate(interleaved_runs(anchor, len(images))):
        peak.step()
        with progress.stage("pass", anchor=int(anchor), index=k, stride=int(stride),
                            frame_ids=ids[:real_len].tolist(), padded=int(PASS_FRAMES - real_len)) as entry:
            # predict() stretches xy to the model size (832x480, or the frame size for
            # the box modes) and indexes _last_row_dense at (int(v), int(u)).
            xyz = predictor.predict([images[i] for i in ids], sampled, dummy_vis, model_k,
                                    depth_map=depth[ids], extrinsics_w2c=w2c[ids])
            if xyz.shape != (PASS_FRAMES, len(sampled), 3) or not np.all(predictor._last_oob_mask):
                raise ValueError("Predictor dropped in-bounds reference queries or frames")
            if unscaled and not np.array_equal(predictor._last_query_uv_model, sampled):
                raise ValueError("predict() rescaled queries of frames that already have the model size")
            real = ids[:real_len] - anchor
            if all_pixels:
                dense = predictor._last_row_dense[:real_len]  # (frames, H, W, 3)
                # equal_nan: track_clip marks non-finite samples as bad (project_all_pixels) instead.
                if (dense.shape[1:3] != (height, width)
                        or not np.array_equal(dense[:, probe_v, probe_u], xyz[:real_len], equal_nan=True)):
                    raise ValueError("predict() samples its track map at other pixels than the all-pixel reshape")
                xyz_map[real] += dense
            else:
                xyz_sum[real] += xyz[:real_len]
            count[real] += 1
            if predictor._last_vis_dense is not None:
                if all_pixels:
                    vis_map[real] += predictor._last_vis_dense[:real_len]
                else:
                    u, v = predictor._last_query_uv_model.astype(np.int64).T
                    vis_sum[real] += predictor._last_vis_dense[:real_len, v, u]
                vis_count[real] += 1
            entry["peak_gb"] = peak.current()
    if np.any(count == 0):
        raise RuntimeError("Interleaved passes missed a frame")
    # Averages in place, so no second (T, N) array; a frame without a visibility vote gets 1.
    xyz_sum /= count[:, None, None]
    np.divide(vis_sum, vis_count[:, None], out=vis_sum, where=vis_count[:, None] > 0)
    vis_sum[vis_count == 0] = 1
    fallback_samples = int(np.count_nonzero(vis_count == 0)) * n
    return xyz_sum, vis_sum, int(count[0]), fallback_samples


def transform_points(points, pose):
    """Apply one or a batch of OpenCV affine transforms to rows of XYZ points."""
    return points @ pose[..., :3, :3].swapaxes(-1, -2) + pose[..., :3, 3][..., None, :]


def project_camera(points, intrinsics):
    """Pinhole projection in each frame. At exactly zero z use the principal point."""
    z = points[..., 2:3]
    rays = np.divide(points, z, out=np.zeros_like(points), where=z != 0)
    rays[..., 2] = 1
    return (rays @ intrinsics.swapaxes(-1, -2))[..., :2]


def project_all_pixels(xyz, prob, anchor_c2w, w2c, intrinsics):
    """World, camera and pixel tracks of a block of frames of an all-pixel run, and its bad samples.

    A sample is bad if its anchor-camera point or visibility is not finite, its world point, camera
    point or pixel is not finite, or its camera z is not > 0. Bad samples are replaced by a point in
    front of the camera before the transforms and the projection, so only valid points are computed
    (no floating-point warnings; an overflow at a tiny z only makes the pixel bad). They come back
    NaN, and prob (a view into the averaged visibility) is set to 0 there in place. Good samples get
    exactly what the other modes compute.
    """
    bad = ~(np.isfinite(xyz).all(-1) & np.isfinite(prob))
    world = transform_points(np.where(bad[..., None], np.array([0, 0, 1], xyz.dtype), xyz), anchor_c2w)
    camera = transform_points(world, w2c)
    bad |= ~(np.isfinite(world).all(-1) & np.isfinite(camera).all(-1) & (camera[..., 2] > 0))
    with np.errstate(over="ignore", invalid="ignore"):
        pixels = project_camera(np.where(bad[..., None], np.array([0, 0, 1], camera.dtype), camera), intrinsics)
    bad |= ~np.isfinite(pixels).all(-1)
    for values in (world, camera, pixels):
        values[bad] = np.nan
    prob[bad] = 0
    return world, camera, pixels, bad


def record_non_finite(bad, queries, size, progress):
    """log["non_finite"] and a non_finite event for the bad samples of an all-pixel run (zeros too,
    so the log shows the check ran); raise if they are more than NON_FINITE_LIMIT of all samples.

    bad is the (T, N) mask of track_clip; queries are [t, x, y] in pixels of the (W, H) = size
    frames, the recorded box. border_tracks counts bad tracks whose query lies within 2 px of the
    box edge (the outer two pixel rows and columns, which the 4 px grids never read).
    """
    width, height = size
    per_track = bad.any(axis=0)
    at_query = bad[queries[:, 0].astype(np.int64), np.arange(bad.shape[1])]
    x, y = queries[:, 1], queries[:, 2]
    border = np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y)) < 2
    samples, total = int(np.count_nonzero(bad)), int(bad.size)
    share = samples / max(total, 1)
    info = dict(samples=samples, share=float(f"{share:.3g}"), total_samples=total, limit=NON_FINITE_LIMIT,
                tracks_any=int(np.count_nonzero(per_track)), tracks_at_query_frame=int(np.count_nonzero(at_query)),
                border_tracks=int(np.count_nonzero(per_track & border)),
                first_frames=np.flatnonzero(bad.any(axis=1))[:5].tolist())
    over = share > NON_FINITE_LIMIT
    progress.runlog.log["non_finite"] = info
    progress.event("non_finite", f"{samples} of {total} samples ({share:.3g}) bad (non-finite or camera z <= 0) "
                   f"in {info['tracks_any']} tracks, {info['tracks_at_query_frame']} at the query frame, "
                   f"{info['border_tracks']} with the query within 2 px of the box edge; first frames "
                   f"{info['first_frames']}; {'above' if over else 'within'} the {NON_FINITE_LIMIT:.0%} limit", **info)
    if over:
        raise ValueError(f"Non-finite trajectory, projection or visibility in {samples} of {total} samples "
                         f"({share:.2%}, {info['tracks_any']} tracks), above the {NON_FINITE_LIMIT:.0%} limit")


def track_clip(predictor, images, depth, w2c, model_k, intrinsics, queries, progress, peak, frame_numbers,
               all_pixels=False):
    """Track `queries` ([t, x, y] in pixels of the frames given to predict()), one query frame
    at a time. frame_numbers are the original Stray numbers of the frames, for the log.
    all_pixels: the queries are every pixel of the frames (see predict_anchor); bad samples are
    marked NaN with conf 0 (project_all_pixels) and counted (record_non_finite) instead of raising
    on the first one, while the camera stays strict."""
    T = len(images)
    c2w = np.linalg.inv(w2c)
    if all_pixels and not all(np.isfinite(a).all() for a in (w2c, c2w, intrinsics)):
        raise ValueError("Non-finite camera pose or intrinsics")
    world = np.empty((T, len(queries), 3), dtype=np.float32)
    camera = np.empty_like(world)
    uv = np.empty((T, len(queries), 2), dtype=np.float32)
    conf = np.zeros((T, len(queries)), dtype=np.float32)
    bad_samples = np.zeros((T, len(queries)), dtype=bool) if all_pixels else None
    passes = {}
    fallback_samples = 0
    for anchor in np.unique(queries[:, 0]).astype(int):
        group = queries[:, 0] == anchor
        peak.start()
        with progress.stage("query_frame", anchor=int(anchor), frame_number=int(frame_numbers[anchor]),
                            queries=int(np.count_nonzero(group))) as entry:
            xyz, prob, num_passes, missing = predict_anchor(predictor, images, depth, w2c, model_k,
                                                            anchor, queries[group, 1:], progress, peak, all_pixels)
            passes[int(anchor)] = num_passes
            fallback_samples += missing
            # The whole suffix at once, or one frame at a time for all pixels, where the
            # transforms' temporaries would otherwise be several more (T, N, 3) arrays.
            block = 1 if all_pixels else len(xyz)
            for s in range(0, len(xyz), block):
                rows = slice(anchor + s, anchor + s + block)
                if all_pixels:  # also sets prob to 0 at the bad samples, before the statistics below
                    world_xyz, camera_xyz, pixels, bad = project_all_pixels(
                        xyz[s:s + block], prob[s:s + block], c2w[anchor], w2c[rows], intrinsics[rows])
                    bad_samples[rows, group] = bad
                else:
                    world_xyz = transform_points(xyz[s:s + block], c2w[anchor])
                    camera_xyz = transform_points(world_xyz, w2c[rows])
                    pixels = project_camera(camera_xyz, intrinsics[rows])
                for dest, values in ((world, world_xyz), (camera, camera_xyz), (uv, pixels)):
                    dest[rows, group] = values
                if s == 0:
                    # The query-frame offset in the pixels of the frames given to predict() (the
                    # model pixels of a box mode); log["query_frame_offset_px"] has it in full-frame
                    # pixels.
                    query_offset = offset_stats(pixels[0] - queries[group, 1:])
            for dest in (world, camera, uv):
                dest[:anchor, group] = dest[anchor, group]
            if all_pixels:  # the held positions before the query frame share its state
                bad_samples[:anchor, group] = bad_samples[anchor, group]
            conf[anchor:, group] = prob
            entry.update(passes=num_passes, visibility_fallback_samples=missing,
                         map_height_width=list(predictor._last_row_dense.shape[1:3]),
                         mean_conf=finite(prob.mean()), visible_share=finite(np.mean(prob > 0.5)),
                         query_offset_frame_px=query_offset, peak_gb=peak.section())
            del xyz, prob, world_xyz, camera_xyz, pixels
    if all_pixels:
        record_non_finite(bad_samples, queries, images[0].size, progress)
        del bad_samples
    elif not all(np.isfinite(a).all() for a in (world, camera, uv, conf, c2w)):
        raise ValueError("Non-finite trajectory, projection, visibility or camera pose")
    if np.any((conf < 0) | (conf > 1)):
        raise ValueError("Visibility decoder returned probabilities outside [0, 1]")
    tracks = dict(queries=queries, tracks2d=uv, tracks3d_world=world, tracks3d_cam=camera,
                  track_depth=camera[..., 2], vis=(conf > 0.5).astype(np.float32),
                  conf=conf, c2w=c2w, intrinsics=intrinsics)
    return tracks, passes, fallback_samples


def write_overlay(frames, tracks, path, fps, trail=8):
    import cv2

    _, H, W, _ = frames.shape
    queries, uv, vis = tracks["queries"], tracks["tracks2d"], tracks["vis"]
    qx = queries[:, 1]
    hue = (qx - qx.min()) / (np.ptp(qx) + 1e-6) * 170
    hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], 1).astype(np.uint8)[None]
    colors = [tuple(map(int, c)) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]
    # The bad samples of an all-pixel run are NaN (vis 0): no point is drawn there and a trail starts
    # after its last bad sample, so no NaN is cast to int. Other modes have no NaN (they raise).
    ok = np.isfinite(uv).all(axis=-1)
    # Keep OpenCV drawing coordinates representable even for tracks close to the camera plane.
    points = np.clip(np.rint(np.where(ok[..., None], uv, 0)), -100000000, 100000000).astype(np.int32)
    start = queries[:, 0].astype(int)
    tmp = path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("Could not open overlay video writer")
    try:
        for t, frame in enumerate(frames):
            img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            for n in np.flatnonzero((start <= t) & (vis[t] > 0.5) & ok[t]):
                first = max(start[n], t - trail)
                gaps = np.flatnonzero(~ok[first:t + 1, n])
                pts = points[first + (gaps[-1] + 1 if len(gaps) else 0):t + 1, n]
                if len(pts) > 1:
                    # The slice is a strided view; OpenCV needs a contiguous int32 point array.
                    cv2.polylines(img, [np.ascontiguousarray(pts.reshape(-1, 1, 2))], False, colors[n], 1,
                                  cv2.LINE_AA)
                cv2.circle(img, tuple(map(int, pts[-1])), 2, colors[n], -1, cv2.LINE_AA)
            writer.write(img)
    finally:
        writer.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", path], check=True)
    tmp.unlink()


def save_outputs(path, clip, mode, settings, tracks, images, depth, w2c, overlay, progress):
    """Write tracks.npz, result.npz and overlay.mp4 to `path`; return the warnings and the arrays
    saved in tracks.npz."""
    from PIL import Image
    from track3d_data import (compact_tracks, crop_to_full_frame, nearest_resize, overlay_subset,
                              scale_intrinsics)

    W, H = clip["size"]
    dense = MODES[mode].get("dense", False)
    # For a box mode orig_size is the recorded box; crop_to_full_frame below replaces this.
    if MODES[mode].get("all_pixels"):
        # The frames are the recorded box (all_pixel_queries checks it), where to_size is the
        # identity; skipping it avoids float64 copies of every track. crop_to_full_frame copies
        # tracks2d and tracks2d_orig separately. Its NaN are the bad samples track_clip marked.
        orig_uv = tracks["tracks2d"]
    else:
        orig_uv = to_size(tracks["tracks2d"], (W, H), clip["orig_size"]).astype(np.float32)
        if not np.isfinite(orig_uv).all():
            raise ValueError("Non-finite projection in the original image")
    arrays = dict(**tracks, tracks2d_orig=orig_uv, frame_idx=clip["frame_idx"], timestamps=clip["timestamps"],
                  fps=np.float32(clip["fps"]), size=clip["size"], orig_size=clip["orig_size"],
                  mode=mode, settings=json.dumps(settings))
    # The stage includes the move to the full frame and the float16 casts, which copy every track
    # (seconds for the million tracks of rgb_box_all).
    with progress.stage("write_tracks", tracks=int(len(tracks["queries"])), dense=dense) as entry:
        if "box" in clip:
            # Queries, 2D tracks and intrinsics are in the pixels of load_clip's frames: the recorded
            # box, or the box resized to the model size. Both go to full-frame pixels here.
            arrays = crop_to_full_frame(arrays, clip["box"], clip["full_size"], model_size=clip["size"])
        saved = compact_tracks(arrays) if dense else arrays
        np.savez_compressed(path / "tracks.npz", **saved)
        entry["bytes"] = (path / "tracks.npz").stat().st_size

    scale = min(1.0, 336 / W, 336 / H)
    small = (int(W * scale), int(H * scale))
    with progress.stage("write_result", width=small[0], height=small[1]) as entry:
        video = np.stack([np.asarray(img.resize(small, Image.Resampling.BILINEAR)) for img in images])
        video = (video.transpose(0, 3, 1, 2).astype(np.float32) / 255).astype(np.float16)
        # Dense runs keep their tracks in tracks.npz only, so result.npz stays small. Its depth,
        # video and intrinsics share the pixels of the frames given to predict(), resized to `small`.
        track_arrays = {} if dense else dict(coords=tracks["tracks3d_world"], visibs=tracks["vis"][..., None])
        np.savez_compressed(path / "result.npz", depths=nearest_resize(depth, *small),
                            video=video, extrinsics=w2c,
                            intrinsics=scale_intrinsics(tracks["intrinsics"], (W, H), small), **track_arrays)
        entry["bytes"] = (path / "result.npz").stat().st_size
    warnings = []
    if overlay:
        try:  # the overlay is only a preview; do not lose the tracks if drawing fails
            extra = {}
            if MODES[mode].get("all_pixels"):
                # The overlay's number of tracks, taken among those with the fewest bad (NaN)
                # samples: tracks without any when there are enough, else (e.g. one whole bad
                # frame) also some with a few, whose bad positions write_overlay skips.
                bad = np.count_nonzero(np.isnan(tracks["tracks2d"][..., 0]), axis=0)
                count = len(overlay_subset(len(bad)))
                most = int(np.partition(bad, count - 1)[count - 1]) if count else 0
                candidates = np.flatnonzero(bad <= most)
                ids = candidates[overlay_subset(len(candidates))]
                extra = dict(max_bad_samples_per_track=most)
                del bad
            else:
                ids = overlay_subset(len(tracks["queries"]))  # every track of a sparse run
            with progress.stage("write_overlay", tracks=int(len(ids)), **extra) as entry:
                shown = {k: tracks[k][ids] if k == "queries" else tracks[k][:, ids]
                         for k in ("queries", "tracks2d", "vis")}
                write_overlay(clip["video"], shown, path / "overlay.mp4", clip["fps"])
                entry["bytes"] = (path / "overlay.mp4").stat().st_size
        except Exception as e:
            warnings.append(f"overlay failed: {e!r}")
            progress.event("warning", warnings[-1])
    return warnings, saved


def saved_track_stats(saved, clip):
    """track_statistics and query_offsets of the arrays saved in tracks.npz, in full-frame pixels."""
    from run_log import track_statistics

    queries = np.array(saved["queries"], np.float32, copy=True)
    if "box" not in clip:  # the queries stay in the pixels of the frames given to predict()
        queries[:, 1:] = to_size(queries[:, 1:], clip["size"], clip["orig_size"])
    full_size = clip.get("full_size", clip["orig_size"])
    tracks2d = saved["tracks2d_orig"]
    stats = track_statistics(queries, tracks2d, saved["vis"], full_size, tracks3d=saved["tracks3d_cam"],
                             moving_px=MOVING_PX)
    # The bad samples of an all-pixel run are NaN (frame by frame: no (T, N, 2) mask).
    if MODES[saved["mode"]].get("all_pixels") and any(np.isnan(frame).any() for frame in tracks2d):
        nan_aware_motion(stats, queries, tracks2d, full_size)
        stats["nan_aware"] = ("moving_share, step_px and off_frame_share_last use each track's non-NaN "
                              "samples only (nan_aware_motion); the bad samples are counted in non_finite")
    return stats, query_offsets(queries, tracks2d)


def nan_aware_motion(stats, queries, tracks2d, size):
    """Recompute moving_share, step_px and off_frame_share_last in track_statistics' per-query-frame
    `stats` from each track's non-NaN samples (the bad samples of an all-pixel run are NaN).

    track_statistics takes a track's largest offset, median step and last position over all its
    frames, so one NaN sample counts the track as static, drops its step and counts it inside the
    frame; one whole bad frame (within NON_FINITE_LIMIT) gives moving_share 0 and no step_px at all.
    Here the largest offset and the median step skip the NaN, a track with no offset or step left
    is left out, and off_frame_share_last covers the tracks not NaN in the last frame. Without NaN
    this gives track_statistics' values. The other fields already skip NaN (its percentiles).
    """
    from run_log import _percentiles

    tracks2d = np.asarray(tracks2d, np.float32)
    width, height = float(size[0]), float(size[1])
    for key, entry in stats["per_query_frame"].items():
        t0 = int(key)
        ids = np.flatnonzero(queries[:, 0] == t0)
        # One query frame (rgb_box_all): a view, not a copy of every track.
        xy = tracks2d[t0:] if len(ids) == len(queries) else tracks2d[t0:, ids]
        largest = np.fmax.reduce(np.linalg.norm(xy - xy[:1], axis=2), axis=0)  # NaN if every offset is
        largest = largest[~np.isnan(largest)]
        entry["moving_share"] = round(float((largest > MOVING_PX).mean()), 4) if len(largest) else None
        last = xy[-1][~np.isnan(xy[-1]).any(axis=1)]
        outside = (last[:, 0] < 0) | (last[:, 0] >= width) | (last[:, 1] < 0) | (last[:, 1] >= height)
        entry["off_frame_share_last"] = round(float(outside.mean()), 4) if len(last) else None
        if len(xy) > 1:
            steps = np.linalg.norm(np.diff(xy, axis=0), axis=2)
            steps.sort(axis=0)  # NaN last
            count = np.count_nonzero(~np.isnan(steps), axis=0)
            cols = np.flatnonzero(count)
            count = count[cols]
            # np.median of each track's non-NaN steps: the middle one or the mean of the middle two.
            entry["step_px"] = _percentiles((steps[(count - 1) // 2, cols] + steps[count // 2, cols]) / 2)
            del steps


def json_default(value):
    """numpy scalars and arrays in a log dict, which json.dump does not know."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        try:
            json.dump(value, f, indent=2, allow_nan=False, default=json_default)
            f.write("\n")
        except Exception:
            os.unlink(f.name)
            raise
    os.replace(f.name, path)


def update_summary(path, row):
    """Put a run's log into summary.json, in place of the row of the same clip and mode or at the
    end, so runs of earlier invocations stay listed."""
    rows = []
    if path.is_file():
        try:
            rows = json.loads(path.read_text())
        except ValueError as exc:
            print(f"warning: {path} is not valid JSON ({exc}); starting a new summary", flush=True)
        if not isinstance(rows, list):
            print(f"warning: {path} does not hold a list of runs; starting a new summary", flush=True)
            rows = []
    row = {k: v for k, v in row.items() if k not in SUMMARY_SKIP}
    key = (row.get("clip"), row.get("mode"))
    for i, old in enumerate(rows):
        if isinstance(old, dict) and (old.get("clip"), old.get("mode")) == key:
            rows[i] = row
            break
    else:
        rows.append(row)
    write_json(path, rows)


def print_summary(rows):
    print(f"\n{'clip':11s} {'mode':18s} {'status':7s} {'frames':>6s} {'fps':>5s} "
          f"{'infer_s':>8s} {'peak_gb':>7s}  error")
    for r in rows:
        print(f"{r['clip']:11s} {r['mode']:18s} {r['status']:7s} {str(r.get('frames', '')):>6s} "
              f"{str(r.get('fps', '')):>5s} {str(r.get('infer_s', '')):>8s} "
              f"{str(r.get('peak_gb', '')):>7s}  {r.get('error', '')[:80]}")


def main():
    args = parse_args()
    sys.path[:0] = [str(args.repo_dir), str(args.common_dir)]
    import torch
    from evaluation.wan_scene_flow_predictor import WanSceneFlowPredictor
    from run_log import RunLog
    from track3d_data import BOXES, has_crop, load_clip

    code_paths = [Path(__file__).resolve(), args.common_dir / "track3d_data.py", args.common_dir / "run_log.py"]
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)")
    jobs = [(name, mode) for name in args.clips for mode in args.modes
            if not MODES[mode].get("box") or has_crop(args.data_dir / name)]
    for name in args.clips:
        for mode in args.modes:
            if (name, mode) not in jobs:
                print(f"{name}/{mode}: no box crop for this clip (common/export_crops.py), skipped")
    predictor, predictor_settings, clip, loaded = None, None, None, None
    rows = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    for i, (name, mode) in enumerate(jobs, 1):
        out = args.out_dir / name / mode
        out.mkdir(parents=True, exist_ok=True)
        log_path = out / "log.json"
        tag = f"[{i}/{len(jobs)}] {name}/{mode}"
        outputs = ["result.npz", "tracks.npz"]
        if not args.no_overlay:
            outputs.append("overlay.mp4")
        if log_path.is_file() and all((out / f).is_file() for f in outputs):
            with log_path.open() as f:
                old = json.load(f)
            if old.get("status") == "ok":
                print(f"{tag}: already done, skipped")
                rows.append(old)
                update_summary(summary_path, old)
                continue

        settings = dict(**MODES[mode], model=model_settings(mode, name), frame_size=frame_size(mode, name),
                        target_fps=TARGET_FPS, max_frames=MAX_FRAMES, trackcraft3r_commit=TRACK_COMMIT,
                        release_ckpt_revision=CKPT_REV, checkpoint_path=str(args.ckpt),
                        model_intrinsics="frame-0 fx, fy, cx, cy from the official user NPZ",
                        output_intrinsics="per-frame calibration of the input depth",
                        coordinates="OpenCV axes, world is frame-0 camera, track_depth is camera z",
                        visibility="conf is the mean decoder probability, or 1 for an active "
                                   "sample without a visibility prediction. vis is conf > 0.5",
                        pre_query="positions held at query frame, visibility and confidence zero",
                        interleaving="strided suffixes sharing the query frame, last input repeated "
                                     "to 12, padded outputs excluded from averages",
                        projection="pinhole, zero camera z projects to the principal point")
        log = dict(clip=name, mode=mode, gpu=gpu, settings=settings, status="running")
        runlog = RunLog(log, code_paths=code_paths)
        progress = RunProgress(runlog, log_path)
        started = time.perf_counter()
        peak = None
        try:
            box = bool(MODES[mode].get("box"))
            fps = MODES[mode].get("fps", TARGET_FPS)
            size = frame_size(mode, name)
            model = model_settings(mode, name)
            key = (name, size, box, fps)
            with progress.stage("load_clip", fps=fps, max_frames=MAX_FRAMES, size=list(size), crop=box,
                                model_size=[model["width"], model["height"]], cached=loaded == key) as entry:
                if loaded != key:
                    # A box mode gets the box resized to its frame size here (bicubic), so
                    # predict() keeps the frames as they are.
                    clip = load_clip(args.data_dir / name, fps=fps, max_frames=MAX_FRAMES, size=size, crop=box)
                    loaded = key
                if tuple(clip["size"]) != size:
                    raise ValueError(f"load_clip returned {clip['size']} frames, expected {size}")
                if box and tuple(clip["box"]) != tuple(BOXES[name]):
                    raise ValueError(f"crop.npz box {clip['box']} disagrees with BOXES {BOXES[name]}")
                entry.update(frames=len(clip["video"]), loaded_fps=round(clip["fps"], 3),
                             box=list(clip["box"]) if box else None,
                             box_size=list(clip["box_size"]) if box else None)
            log.update(frames=len(clip["video"]), fps=round(clip["fps"], 3))
            if box:
                log["box"] = list(clip["box"])
            print(f"{tag}: {log['frames']} frames at {log['fps']} fps")

            queries, snap = mode_queries(mode, args.data_dir / name, clip)
            log["model_input"] = info = model_input_info(mode, clip, model, queries, snap)
            progress.event("model_input", f"{info['frame_width']}x{info['frame_height']} frames, model "
                           f"{info['width']}x{info['height']}, recorded source {info['source_size']}",
                           aspect_change_percent=info["aspect_change_percent"], scale_x=info["scale_x"],
                           scale_y=info["scale_y"], predictor_resizes=info["predictor_resizes"])
            if snap is not None:
                progress.event("query_snap", f"{snap['requested']} queries snapped to model pixel centers",
                               **snap)
            progress.event("queries", f"{len(queries)} queries", per_query_frame=info["queries_per_query_frame"])

            if MODES[mode]["depth"] == DA3_MODEL or predictor_settings != model:
                # Give DA3 the whole GPU for its joint depth and pose pass over the clip, or
                # rebuild the predictor for another model size.
                predictor, predictor_settings = None, None
                gc.collect()
            torch.cuda.empty_cache()
            peak = PeakMemory(torch)
            prep = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="inputs-", dir=args.work) as tmp:
                images, depth, w2c, model_k, intrinsics = prepare_input(args, mode, clip, Path(tmp), progress)
            log.update(prepare_s=round(time.perf_counter() - prep, 2),
                       model_fx_fy_cx_cy=model_k.tolist())
            if predictor is None:
                predictor_settings = model
                peak.start()
                with progress.stage("build_predictor", width=model["width"], height=model["height"]) as entry:
                    predictor = WanSceneFlowPredictor(checkpoint_path=str(args.ckpt), device="cuda",
                                                      **predictor_settings)
                    entry["peak_gb"] = peak.section()
            else:
                progress.event("predictor_reused", "same model settings as the previous run",
                               peak_gb=peak.section())
            start_infer = time.perf_counter()
            tracks, passes, fallback = track_clip(predictor, images, depth, w2c, model_k, intrinsics,
                                                  queries, progress, peak, clip["frame_idx"],
                                                  all_pixels=bool(MODES[mode].get("all_pixels")))
            torch.cuda.synchronize()
            log.update(infer_s=round(time.perf_counter() - start_infer, 2),
                       queries=len(tracks["queries"]), passes_per_query_frame=passes,
                       visibility_fallback_samples=fallback, peak_gb=peak.run_peak(),
                       peak_scope="main PyTorch process only; DA3 runs in a separate process",
                       peak_note=PEAK_NOTE, host_peak_rss_gb=dict(after_tracking=host_peak_rss_gb()),
                       host_rss_note=HOST_RSS_NOTE)
            progress.save()
            with tempfile.TemporaryDirectory(prefix="outputs-", dir=out) as tmp:
                staging = Path(tmp)
                warnings, saved = save_outputs(staging, clip, mode, settings, tracks, images, depth, w2c,
                                               not args.no_overlay, progress)
                for filename in outputs:
                    if (staging / filename).exists():  # overlay.mp4 is missing if drawing failed
                        os.replace(staging / filename, out / filename)
                log["warnings"] = warnings
            log["host_peak_rss_gb"]["after_saving"] = host_peak_rss_gb()
            del tracks, images, depth  # the statistics read the saved arrays only
            try:  # the statistics only describe the saved tracks; a failure must not fail the run
                with progress.stage("track_stats"):
                    log["track_stats"], log["query_frame_offset_px"] = saved_track_stats(saved, clip)
            except Exception as exc:
                warnings.append(f"track statistics failed: {exc!r}")
                progress.event("warning", warnings[-1])
            log["status"] = "ok"
            del saved
        except Exception as exc:
            log.update(status="error", error=repr(exc), traceback=traceback.format_exc())
            print(log["traceback"], file=sys.stderr)
            predictor = None
        runlog.finish(out)
        try:  # a failed run gets a host peak too; the per-stage fields cover the failed stage
            log.setdefault("host_peak_rss_gb", {})["at_exit"] = host_peak_rss_gb()
            log.setdefault("host_rss_note", HOST_RSS_NOTE)
        except Exception as exc:
            log.setdefault("warnings", []).append(f"host peak memory unavailable: {exc!r}")
        if peak is not None:  # the resets make finish()'s value count from the last section only
            try:
                run_peak = peak.run_peak()
                log.setdefault("peak_gb", run_peak)  # a failed (e.g. out-of-memory) run keeps its peak
                if "torch_peak_so_far_gb" in log:
                    log["torch_peak_so_far_gb"] = run_peak
            except Exception as exc:
                log.setdefault("warnings", []).append(f"run peak memory unavailable: {exc!r}")
        log["total_s"] = round(time.perf_counter() - started, 2)
        write_json(log_path, log)
        rows.append(log)
        update_summary(summary_path, log)
        print(f"{tag}: {log['status']} in {log['total_s']} s")
    print_summary(rows)
    ok = sum(row["status"] == "ok" for row in rows)
    print(f"\nDone: {ok} of {len(rows)} runs ok. Results: {args.out_dir}")
    return int(ok != len(rows))


if __name__ == "__main__":
    sys.exit(main())

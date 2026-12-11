"""Run metric, video-only Track4World on the shared Stray clips.

rgb uses demo.load_model's eval/v1.json, seqlen=16, use_3d=True and the DA3
branch of --coordinate world_depthanythingv3. The local track4world_da3.pth
is loaded with the official nested-backbone key remapping. --metric_scale is
on and --use_original_backbone is off. No LiDAR or ARKit data enters the model.

After load_clip(fps=10, max_frames=200), run_demo's --image_size 640 and
INTER_LINEAR yield 640x448 from stored 960x720 RGB. Each distinct query frame
starts a 3d_ff run with --Ts -1 (every remaining frame) and --inference_iters 4.
We call infer directly because forward_video3d_ff discards intrinsics. We keep
run_demo's outer CUDA fp16 autocast, forward_video3d_ff's inner CUDA float32
context and all infer defaults, including force_projection and use_da3_focal.

infer adds the reference point map to the predicted scene flow, then unprojects
the target pixel and depth. Its returned flow_3d[t] is in target camera t, as
used by evaluation/track/eval.py:transform_to_first_frame. Both flow maps are
indexed by pixels of the suffix's first frame. process_geometry inverts DA3
OpenCV world-to-camera extrinsics. All groups use the full run's poses relative
to camera 0. Beyond get_fmaps' 128-frame DA3 batch, the next batch has its own
world origin. The first later suffix sees frames 127 and 128 in one batch and
supplies their relative pose to connect the two full-run coordinate systems.

rgb_box512_dense and rgb_box704_dense (optional, clips with a box only: pen, shoelace) resize the
clip's box (BOXES and load_clip(crop=True) in common/track3d_data.py) so that its long side is 512
or 704 px and both sides are multiples of 64, as demo.py requires (box_model_size: pen 512x320 and
704x448, shoelace 512x512 and 704x640, so the aspect ratio changes by up to about 7%). load_clip
returns the resized box, which the model receives as it is. The requested queries are every 4
recorded box pixels at the reference query frames. The 3d_ff maps hold one track per model pixel,
so each query is snapped to the nearest model pixel centre and reads that pixel's track; a bilinear
mix of neighbouring pixels would average the pen's and the table's motion at the pen's edge. The
snapped position is saved as the query, so every track starts at its query. Results are moved back
to full-frame pixels (crop_to_full_frame). infer centres the principal point on its input, the box
centre here, so box 3D tracks are offset from the recorded camera by a depth-proportional X/Y shift;
log.json's principal_point states it.

rgb_box_all (optional, same clips) tracks every pixel of frame 0 on the box at the recorded
resolution: one 3d_ff pass from frame 0, whose maps hold one track per pixel, so
the tracks are the maps reshaped (pixel_maps), in the row-major order of the queries
(dense_queries step 1). One DA3 call over 113 frames of 1408x832 ran out of memory, so during this
mode's infer DA3Subchunks replaces forward_point: each DA3 call runs in sub-chunks of at most 64
frames (48, 32, 16 after an out-of-memory error) that repeat one frame of the previous sub-chunk,
and every sub-chunk is brought into the first one's scale and world frame before the tracker
starts. The poses then share one frame, so full_run_poses' batch join is skipped. An out-of-memory
error past DA3 (the tracker's all-pairs correlation volumes grow with (H/8 * W/8)^2) ends the run
with status "oom" and a record of where it happened; there is no other fallback. This mode also
reads the outermost pixel rows and columns, so a few non-finite samples (at most NON_FINITE_LIMIT
of all) are kept as NaN with vis and conf 0 instead of failing the run (mark_non_finite,
log.json's non_finite; track_stats' non_finite_tracks says how far they can bias the track
statistics); every other mode still stops at the first one.

Every run keeps a detailed log.json (common/run_log.py: stages, events, environment, model
input, track statistics). It is written with status "running" when the run starts and again
after every stage, so a killed run still leaves its log. results/summary.json keeps one row per
clip and mode across invocations.

Results are written under results/<clip>/<mode>/ for viewer/track3d_viewer.py.
"""

import argparse
import contextlib
import functools
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLIPS = ["pour_lid", "pen", "stir", "shoelace", "paper_fold", "shirt_fold"]
SETTINGS = dict(
    coordinate="world_depthanythingv3", metric_scale=True, mode="3d_ff", Ts=-1,
    image_size=640, inference_iters=4, seqlen=16, use_3d=True,
    force_projection=True, use_da3_focal=True, target_fps=10, max_frames=200,
    config_path="track4world/config/eval/v1.json", visibility_threshold=0.5,
    track4world_commit="1c2a0f814d8352d2750527b70a6c546e056c2c67",
)
SIZE_MULTIPLE = 64  # demo.py: both sides of the input must be divisible by 64 (it never pads)
# Box modes: the 3d_ff maps hold one track per model pixel, so each requested query reads the
# track of the model pixel nearest to it (box_queries, pixel_sample) instead of a bilinear mix.
SNAPPED = "nearest model pixel centre, saved as the query"
DA3_SUBCHUNKS = (64, 48, 32, 16)  # rgb_box_all: frame limits of a DA3 sub-chunk, the next after each OOM
SCALE_EPS = 1e-6  # forward_point divides by (mean point norm + 1e-6)
NON_FINITE_LIMIT = 0.01  # rgb_box_all: largest share of non-finite samples marked NaN; more stops the run
BORDER_PX = 2  # rgb_box_all's non_finite log: queries this close to the box edge count as border tracks
MODES = {
    "rgb": {},
    "rgb_box512_dense": dict(image_size="box_model_size long side", dense=True, box=True, query_step=4,
                             long_side=512, multiple=SIZE_MULTIPLE, query_input=SNAPPED),
    "rgb_box704_dense": dict(image_size="box_model_size long side", dense=True, box=True, query_step=4,
                             long_side=704, multiple=SIZE_MULTIPLE, query_input=SNAPPED),
    # Every pixel of frame 0 on the recorded box; DA3 runs in sub-chunks (DA3Subchunks).
    "rgb_box_all": dict(image_size="box at the recorded resolution", dense=True, box=True, all_pixels=True,
                        query_step=1, query_frames=[0], long_side=None, multiple=SIZE_MULTIPLE,
                        query_input="every pixel centre of frame 0; each track is its own pixel's map entry",
                        queries_to_model="none: one 3d_ff pass from frame 0 tracks every pixel, its maps are "
                                         "reshaped into one track per query",
                        da3_subchunk_limits=list(DA3_SUBCHUNKS)),
}
REF_SIZE = (518, 392)
REF_GRID, REF_EXTRA_FRACS, REF_EXTRA_GRID, REF_MARGIN = (32, 24), (1 / 3, 2 / 3), (16, 12), 8
DA3_BATCH = 128  # Track4World.get_fmaps, depthanythingv3 branch


def mode_settings(mode):
    """SETTINGS with a mode's own image size and query set."""
    return dict(SETTINGS, **MODES[mode])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", nargs="+", default=CLIPS)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=["rgb"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "preprocessed_data")
    p.add_argument("--common-dir", type=Path, default=ROOT / "common")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")
    work = Path(os.environ.get("TRACK4WORLD_WORK", HERE / "work"))
    p.add_argument("--repo-dir", type=Path, default=work / "Track4World")
    p.add_argument("--ckpt", type=Path, help="Defaults to <repo-dir>/checkpoints/track4world_da3.pth")
    p.add_argument("--no-overlay", action="store_true", help="Skip overlay.mp4")
    args = p.parse_args()
    args.repo_dir = args.repo_dir.resolve()
    args.ckpt = (args.ckpt or args.repo_dir / "checkpoints/track4world_da3.pth").resolve()
    return args


def configure_repo(repo):
    """Expose the official tree, its absolute DA3 imports and the pinned utils3d checkout."""
    utils = repo / "utils3d"
    paths = [repo, repo / "track4world/nets/external"]
    if (utils / "utils3d/__init__.py").is_file():
        paths.insert(0, utils)
    elif not (utils / "__init__.py").is_file():
        raise ImportError(f"Cannot find the pinned utils3d package under {utils}")
    sys.path[:0] = [str(path) for path in paths]


def build_model(repo, checkpoint):
    """CPU half of demo.load_model, shared by online setup and offline inference."""
    import torch

    configure_repo(repo)
    from track4world.nets.model import Track4World

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    with (repo / SETTINGS["config_path"]).open() as f:
        config = json.load(f)
    model = Track4World(**config["model"], seqlen=SETTINGS["seqlen"], use_3d=SETTINGS["use_3d"],
                        use_model=SETTINGS["coordinate"].split("_")[-1])
    model.load_pretrained_with_remap(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.use_metric_scale = SETTINGS["metric_scale"]
    return model.requires_grad_(False).eval()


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


def box_queries(clip_dir, data, size, step):
    """Queries [t, x, y] of a box run in model pixels, snapped to pixel centres, and snap statistics.

    The requested points are every `step` recorded box pixels at the reference query frames, the
    same physical points in every box mode. Each moves to the nearest model pixel centre (np.rint,
    so an exact tie goes to the even pixel) and later reads that pixel's track (pixel_sample).
    Snap distances are measured in recorded box pixels. Points that land on the same model pixel
    keep their own (duplicate) rows, so the rows stay those of the requested grid.
    """
    from track3d_data import dense_queries, reference_query_frames, resize_points

    box_size = tuple(int(v) for v in data["box_size"])
    width, height = size
    frames = reference_query_frames(clip_dir, data["frame_idx"])
    requested = dense_queries(len(data["frame_idx"]), box_size, step, frames=frames)
    queries = requested.copy()
    queries[:, 1:] = np.clip(np.rint(resize_points(requested[:, 1:], box_size, size)), 0, [width - 1, height - 1])
    distance = np.linalg.norm(resize_points(queries[:, 1:], size, box_size) - requested[:, 1:], axis=1)
    snap = dict(requested=len(requested), grid_step_model_px=[round(step * width / box_size[0], 3),
                                                               round(step * height / box_size[1], 3)],
                median_recorded_px=round(float(np.median(distance)), 3),
                max_recorded_px=round(float(distance.max()), 3),
                duplicates=int(len(queries) - len(np.unique(queries, axis=0))))
    return queries, snap


def run_queries(clip_dir, data, frames, settings):
    """Queries [t, x, y] in model pixels for a run, plus snap statistics for box runs (else None)."""
    from track3d_data import dense_queries

    T, H, W, _ = frames.shape
    if settings.get("all_pixels"):
        # Every pixel centre of frame 0, row by row, the order of an (H, W) map's reshape; the model
        # frames must be the recorded box so that these are also box pixels.
        if (W, H) != tuple(int(v) for v in data["box_size"]):
            raise ValueError(f"all-pixel run needs the unresized box {data['box_size']}, model frames are {W}x{H}")
        return dense_queries(T, (W, H), settings["query_step"], frames=settings["query_frames"]), None
    if settings.get("box"):
        return box_queries(clip_dir, data, (W, H), settings["query_step"])
    return make_queries(T, (W, H)), None


def frame_size(width, height, image_size=SETTINGS["image_size"]):
    scale = min(image_size / height, image_size / width)
    return int(width * scale) // SIZE_MULTIPLE * SIZE_MULTIPLE, int(height * scale) // SIZE_MULTIPLE * SIZE_MULTIPLE


def load_inputs(clip_dir, clip, settings, log):
    """A run's load_clip dict, its model frames and the (W, H) the frames were resized from.

    Box modes resize the box once, in load_clip (bicubic), to box_model_size, and the model gets
    those frames as they are. Other modes keep run_demo's frame_size and INTER_LINEAR resize of
    the stored 960x720 frames.
    """
    from track3d_data import BOXES, box_model_size, load_clip

    load = dict(fps=settings["target_fps"], max_frames=settings["max_frames"], depth_size="native")
    if not settings.get("box"):
        import cv2

        data = load_clip(clip_dir, size=None, **load)
        source = tuple(data["size"])
        size = frame_size(*source, settings["image_size"])
        video = data.pop("video")
        return data, np.stack([cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR) for rgb in video]), source
    x0, y0, x1, y1 = BOXES[clip]
    source = (x1 - x0, y1 - y0)
    size = box_model_size(source, settings["long_side"], settings["multiple"])
    data = load_clip(clip_dir, size=size, crop=True, **load)
    if tuple(data["box_size"]) != source:
        raise ValueError(f"{clip}: crop.npz box {data['box']} does not match BOXES {BOXES[clip]}")
    settings["image_size"] = max(size)
    log["box"] = list(data["box"])
    return data, data.pop("video"), source


def model_input(data, frames, source, queries, settings, snap):
    """What the model receives, for log.json: its frame size against the frames it was resized
    from (the recorded box, or the stored 960x720 frames), the frames and the queries."""
    T, H, W, _ = frames.shape
    times = np.unique(queries[:, 0]).astype(int)
    step = settings.get("query_step")
    box = "box" in data
    info = dict(
        width=W, height=H, multiple=SIZE_MULTIPLE, source_size=list(source),
        aspect_change_percent=round(((W / H) / (source[0] / source[1]) - 1) * 100, 2),
        scale_x=round(W / source[0], 4), scale_y=round(H / source[1], 4),
        box=list(data["box"]) if box else None, box_size=list(data["box_size"]) if box else None,
        frames=T, fps=round(float(data["fps"]), 3), query_frames=times.tolist(),
        query_frame_numbers=data["frame_idx"][times].tolist(), query_step=step,
        query_subsample=1 if step else None, queries=len(queries),
        queries_per_frame={str(t): int((queries[:, 0] == t).sum()) for t in times.tolist()},
        query_input=settings.get("query_input", "bilinear sample of the dense maps at the query"))
    if snap is not None:
        info["query_snap"] = snap
    if settings.get("all_pixels"):
        info["all_pixels"] = True
    return info


def bilinear_sample(field, xy, product=False):
    """Sample a (T,H,W,C) tensor or array at fixed first-frame pixel centers.

    Gather only the four neighbors on the field's device. For visibility,
    form save_ff's two-channel product at each pixel before interpolation.
    """
    _, height, width, _ = field.shape
    x, y = np.clip(xy, [0, 0], [width - 1, height - 1]).T
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = x - x0, y - y0
    weights = np.stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy], axis=1)
    corners = field[:, np.stack([y0, y0, y1, y1], axis=1), np.stack([x0, x1, x0, x1], axis=1)]
    if product:
        corners = corners[..., :1] * corners[..., 1:2]
    if not isinstance(corners, np.ndarray):
        corners = corners.detach().float().cpu().numpy()
    return (corners * weights.astype(np.float32)[None, :, :, None]).sum(axis=2, dtype=np.float32)


def pixel_sample(field, xy, product=False):
    """Read a (T,H,W,C) tensor or array at whole first-frame pixels (snapped box queries).

    Nothing is mixed across pixels, so a query on an object's edge keeps its own pixel's track
    (bilinear_sample would add its neighbours' weight-zero values, and a non-finite neighbour
    would still spoil it). product as in bilinear_sample.
    """
    x, y = np.rint(xy).astype(np.int64).T
    values = field[:, y, x]
    if product:
        values = values[..., :1] * values[..., 1:2]
    if not isinstance(values, np.ndarray):
        values = values.detach().float().cpu().numpy()
    return np.asarray(values, np.float32)


def pixel_maps(motion, xy, size):
    """Every pixel's track from infer's motion maps (rgb_box_all): host float32 (T, H*W, 2) 2D
    positions, (T, H*W, 3) 3D points and (T, H*W) visibility scores.

    xy must list every pixel centre of the maps row by row (checked), the order of an (H, W) map's
    reshape, so each map is reshaped instead of gathered at 1.2 M indices; the values are the ones
    pixel_sample would read. Each map is taken out of `motion` and copied to the host on its own.
    """
    width, height = size
    rows, cols = np.indices((height, width))
    xy = np.asarray(xy)
    if xy.shape != (width * height, 2) or not (np.array_equal(xy[:, 0], cols.ravel())
                                               and np.array_equal(xy[:, 1], rows.ravel())):
        raise ValueError("all-pixel queries do not follow the maps' row-major pixel order")
    del rows, cols
    flow2d = motion.pop("flow_2d")[0]
    T = flow2d.shape[0]
    uv = flow2d.permute(0, 2, 3, 1).reshape(T, width * height, 2).float().cpu().numpy()
    del flow2d
    xyz = motion.pop("flow_3d")[0].reshape(T, width * height, 3).float().cpu().numpy()
    visconf = motion.pop("visconf_maps_e")[0]
    score = (visconf[:, 0] * visconf[:, 1]).reshape(T, width * height).float().cpu().numpy()  # as pixel_sample
    return uv, xyz, score


def host_rss_peak_gb():
    """Peak resident set of this process so far (ru_maxrss, KiB on Linux), for log.json."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def subchunk_frames(remaining, limit, overlap):
    """New frames for the next DA3 sub-chunk: `remaining` frames spread evenly over the fewest
    sub-chunks of at most `limit` frames, where each sub-chunk after the first repeats one earlier
    frame (`overlap` is 0 for the first sub-chunk of an infer, else 1)."""
    first = limit - overlap
    count = 1 + max(0, math.ceil((remaining - first) / (limit - 1)))
    return min(first, math.ceil(remaining / count))


def finite(value, digits):
    """round(value, digits), or None for a non-finite value (log.json allows no NaN)."""
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def quantiles(values, digits=4):
    """p10, median and p90 of a 1D array for log.json (None when it is empty)."""
    if not values.size:
        return None
    return dict(zip(("p10", "median", "p90"), (finite(v, digits) for v in np.percentile(values, [10, 50, 90]))))


class DA3Subchunks:
    """Track4World.forward_point in DA3 sub-chunks for one infer (rgb_box_all).

    get_fmaps hands forward_point up to DA3_BATCH frames at once, and one DA3 call over 113 frames
    of the 1408x832 pen box ran out of memory (dinov2 swiglu_ffn, 5.09 GiB = 113 frames x 5901
    tokens x 4096 x 2 bytes). Installed in place of model.forward_point (da3_subchunks), this splits
    every call into sub-chunks of at most DA3_SUBCHUNKS[level] frames (subchunk_frames), moving to
    the next limit after an out-of-memory error. Every sub-chunk after the first starts with the
    last frame kept so far, also across get_fmaps' 128-frame batches, and that frame's outputs are
    dropped again. forward_point's outputs are made consistent with the first sub-chunk's:
      - points, pm (points at 1/8) and world_points are divided by the call's own mean point norm,
        which it stores as _metric_scale, and so are the pose translations. Multiplying them by
        (s_i + 1e-6) / (s_0 + 1e-6) replaces s_i with the first sub-chunk's s_0 exactly; both are
        norms of DA3's metric points in meters. The median depth ratio on the overlap frame would
        give the same factor if the two DA3 estimates agreed there; it is logged as a residual.
      - camera_poses (camera-to-world) and world_points are in the sub-chunk's own world frame;
        the overlap frame k carries them over: A = c2w_prev(k) @ inv(c2w_i(k)) is applied to both.
      - fmaps, ctxfeat, fmaps3d_detail (features) and mask (DA3 confidence) carry no scale or frame.
      - _metric_scale and _da3_focal (the mean focal of a call, normalised by the diagonal) are set
        back to the first sub-chunk's; infer applies them to all frames, as after a single call.
    Features of different sub-chunks come from separate DA3 and aggregator passes, as they already
    do across get_fmaps' 128-frame batches. Each attempt is a stage with its own GPU peak and an
    event; the overlap residuals (depth ratio, pose change, world point distance) show how far
    neighbouring sub-chunks disagree.
    """

    def __init__(self, model, frames, progress):
        self.model, self.frames, self.progress = model, frames, progress
        self.forward_point = model.forward_point  # the official method, bound to the model
        self.level = 0  # index into DA3_SUBCHUNKS
        self.done = 0  # frames of this infer whose outputs are final
        self.kept = []  # stage entries of the kept sub-chunks
        self.fallbacks = 0
        self.ref = self.last = None  # first sub-chunk's scale and focal; the last kept frame
        self.finished = None  # time.monotonic() when the last frame's outputs were final
        self.entry = None  # stage entry of the latest attempt

    def __call__(self, image, current_batch_size=4, for_flow=False, num_tokens=None):
        """forward_point as get_fmaps calls it (batch 1, for_flow=True, native resolution)."""
        import torch

        if current_batch_size != 1 or not for_flow or num_tokens is not None:
            raise ValueError("DA3 sub-chunks only replace get_fmaps' forward_point call of a single video")
        frames = image.reshape(-1, 3, *image.shape[-2:])
        parts, new = [], 0
        while new < len(frames):
            overlap = 0 if self.last is None else 1
            limit = DA3_SUBCHUNKS[self.level]
            take = subchunk_frames(len(frames) - new, limit, overlap)
            chunk = frames[new:new + take]
            if overlap:
                chunk = torch.cat([self.last["image"], chunk])
            try:
                parts.append(self.attempt(chunk, overlap, limit))
            except torch.cuda.OutOfMemoryError as exc:
                # The next limit that actually shortens this sub-chunk: balancing can give the same
                # length at two limits (shoelace's 128-frame batch is 43/44/43 frames at 64 and at 48).
                level = self.level + 1
                while (level < len(DA3_SUBCHUNKS)
                       and subchunk_frames(len(frames) - new, DA3_SUBCHUNKS[level], overlap) + overlap >= len(chunk)):
                    level += 1
                smaller = DA3_SUBCHUNKS[level] if level < len(DA3_SUBCHUNKS) else None
                skipped = list(DA3_SUBCHUNKS[self.level + 1:level])
                self.progress.event(
                    "da3_oom", f"DA3 sub-chunk of {len(chunk)} frames (limit {limit}) ran out of memory; "
                    + (f"retrying with at most {smaller} frames" if smaller
                       else "no smaller limit shortens it, the run stops"),
                    frames=[self.done - overlap, self.done - overlap + len(chunk) - 1], limit=limit,
                    next_limit=smaller, skipped_limits=skipped, error=str(exc)[:500])
                if smaller is None:
                    raise
                if self.entry is not None:  # main() skips a recovered attempt when it names the failed stage
                    self.entry["recovered"] = f"retried with limit {smaller}"
                    self.progress.save()
                self.level = level
                self.fallbacks += 1
                retry = True
            else:
                new += take
                retry = False
            if retry:  # outside the except block, so the failed attempt's tensors are already released
                torch.cuda.empty_cache()
        return tuple(torch.cat(maps) if len(maps) > 1 else maps[0] for maps in zip(*parts))

    def attempt(self, chunk, overlap, limit):
        """forward_point on one sub-chunk, aligned to the first one; returns its outputs without the overlap frame."""
        import torch

        first = self.done - overlap
        self.entry = None
        self.progress.reset_peak()
        try:
            with self.progress.stage("da3_subchunk", index=len(self.kept), frames=[first, first + len(chunk) - 1],
                                     count=len(chunk), overlap=overlap, limit=limit) as entry:
                self.entry = entry
                try:
                    out = list(self.forward_point(chunk[None], current_batch_size=1, for_flow=True))
                    torch.cuda.synchronize()
                finally:
                    entry["own_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                entry.update(self.align(out, overlap))
        finally:
            self.progress.reset_peak()
        points, mask, world, c2w = out[4:8]
        self.last = dict(image=chunk[-1:].clone(), depth=points[-1, 2].clone(), mask=mask[-1, 0].clone(),
                         world=world[-1].clone(), c2w=c2w[-1].double())
        self.kept.append(entry)
        self.done += len(chunk) - overlap
        if self.done == self.frames:
            self.finished = time.monotonic()
        self.progress.event("da3_subchunk", f"frames {entry['frames']} in {entry['seconds']} s, "
                            f"peak {entry['own_peak_gb']} GB, scale ratio {entry.get('scale_ratio', 1.0)}",
                            index=entry["index"], depth_ratio=entry.get("depth_ratio"),
                            pose_difference=entry.get("pose_difference"))
        return [x[overlap:] for x in out]

    def align(self, out, overlap):
        """Bring one sub-chunk's forward_point outputs (a list, changed in place) into the first
        sub-chunk's scale and world frame; returns the log fields."""
        import torch

        model = self.model
        scale, focal = model._metric_scale, model._da3_focal
        info = dict(metric_scale=finite(scale, 5), normalised_focal=finite(focal, 5))
        if not overlap:
            self.ref = dict(scale=scale, focal=focal)
            return info
        _, _, _, pm, points, mask, world, c2w = out
        ratio = float((scale + SCALE_EPS) / (self.ref["scale"] + SCALE_EPS))
        for x in (pm, points, world):
            x.mul_(ratio)
        c2w[:, :3, 3] *= ratio
        prev = self.last
        A = prev["c2w"] @ torch.linalg.inv(c2w[0].double())
        out[7] = (A @ c2w.double()).to(c2w.dtype)
        rot, shift = A[:3, :3].to(world.dtype), A[:3, 3].to(world.dtype)
        world = out[6] = (rot @ world.flatten(2)).view_as(world).add_(shift.view(1, 3, 1, 1))
        model._metric_scale, model._da3_focal = self.ref["scale"], self.ref["focal"]

        # Residuals on the overlap frame, over pixels both sub-chunks trust (DA3 confidence above
        # infer's mask threshold) with positive depth.
        depth = points[0, 2]
        depth_ratio = depth / prev["depth"]
        valid = ((mask[0, 0] > model.mask_threshold) & (prev["mask"] > model.mask_threshold)
                 & (depth > 0) & (prev["depth"] > 0) & torch.isfinite(depth_ratio))
        depth_ratio = depth_ratio[valid].float().cpu().numpy()
        meters = float(self.ref["scale"])
        distance = ((world[0] - prev["world"]).norm(dim=0)[valid] * meters).float().cpu().numpy()
        moved = pose_motion(A.cpu().numpy()[None])
        median = np.median(depth_ratio) if depth_ratio.size else None
        info.update(
            scale_ratio=finite(ratio, 5),
            scale_ratio_overlap=None if median is None else finite(ratio / median, 5),
            focal_ratio=finite(focal / self.ref["focal"], 5),
            overlap_pixels=int(depth_ratio.size),
            depth_ratio=quantiles(depth_ratio),
            pose_difference=dict(rotation_deg=finite(moved["max_rotation_deg"], 4),
                                 translation_m=finite(moved["max_translation_m"] * meters, 5)),
            point_distance_m=quantiles(distance, 5),
            residual_note="overlap frame: this sub-chunk's depth over the previous one's after the scale ratio; "
                          "the rigid change that moved this sub-chunk's world onto the previous one's (each DA3 world "
                          "is its sub-chunk's reference view, so near identity for a static camera); distance of the "
                          "overlap frame's world points after both corrections")
        return info

    def summary(self, now):
        """Infer stage fields once infer has returned (after torch.cuda.synchronize)."""
        import torch

        if self.done != self.frames:
            raise ValueError(f"DA3 sub-chunks covered {self.done} of {self.frames} frames")
        da3_peak = max(entry["own_peak_gb"] for entry in self.kept)
        tracker_peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)  # since the last sub-chunk's reset
        return dict(da3_subchunks=len(self.kept), da3_limit=DA3_SUBCHUNKS[self.level],
                    da3_oom_fallbacks=self.fallbacks, da3_seconds=round(sum(e["seconds"] for e in self.kept), 2),
                    da3_peak_gb=da3_peak, tracker_s=round(now - self.finished, 2), tracker_peak_gb=tracker_peak,
                    own_peak_gb=max(da3_peak, tracker_peak),
                    tracker_note="tracker_s and tracker_peak_gb cover everything after the last DA3 sub-chunk: "
                                 "get_fmaps' concatenation, the 3d_ff windows and infer's post-processing")

    def oom_record(self, exc, size):
        """log.json's record of an out-of-memory error during infer: where, the error and the sizes involved."""
        import torch

        width, height = size
        tokens = (width // 8) * (height // 8)
        seqlen = SETTINGS["seqlen"]
        record = dict(stage="da3" if self.done < self.frames else "tracker", error=str(exc)[:500],
                      frames=self.frames, width=width, height=height, da3_frames_done=self.done,
                      da3_limit=DA3_SUBCHUNKS[self.level], da3_oom_fallbacks=self.fallbacks,
                      peak_since_last_reset_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        if self.done == self.frames:
            record.update(
                feature_grid=[width // 8, height // 8], window_frames=seqlen,
                corr_volume_gib=round(seqlen * tokens ** 2 * 4 / 2**30, 2),
                corr_note="corr_volume_gib is one float32 all-pairs volume of a window at pyramid level 0; "
                          "forward_window_unified builds three (features, context, point maps), each with "
                          "5 levels (about 1.33x level 0), and rebuilds the point-map one every iteration")
        return record


@contextlib.contextmanager
def da3_subchunks(model, frames, size, progress):
    """Run the model's DA3 calls through DA3Subchunks inside the block, and restore forward_point after it.

    An out-of-memory error inside the block is recorded as log.json's "oom" (DA3Subchunks.oom_record)
    and raised again.
    """
    import torch

    progress.event("peak_reset", "GPU peak statistics are reset around each DA3 sub-chunk: own_peak_gb is a "
                   "sub-chunk's own peak, torch_peak_so_far_gb of later stages and events counts from the latest "
                   "reset, and peak_gb and the top-level torch_peak_so_far_gb keep the run's maximum")
    chunker = DA3Subchunks(model, frames, progress)
    model.forward_point = chunker
    try:
        yield chunker
    except torch.cuda.OutOfMemoryError as exc:
        progress.runlog.log["oom"] = chunker.oom_record(exc, size)
        raise
    finally:
        del model.forward_point  # the class method again


@contextlib.contextmanager
def lean_corr_blocks(progress):
    """Lower the tracker's peak GPU memory inside the block without changing any value (rgb_box_all).

    At the recorded box size, one window's all-pairs correlation at pyramid level 0 is 16 x (W/8 x H/8)^2
    float32 values (20 GiB for the 1408x832 pen box), and forward_window_unified keeps three 5-level
    pyramids (features, context, point maps). On an H200 (139.8 GiB) the pen run ran out of memory in
    the second iteration's rebuild of the point-map pyramid: three pyramids (79.8 GiB) and the new
    level-0 product (20.0 GiB) on top of about 24 GiB of weights, frames and features (123.7 GiB
    allocated; the last part grows with the frame count), when CorrBlock.corr asked for 20 GiB more
    for `corr / sqrt(dim)`. With this block the pen run peaked at 110.3 GiB.
    Two changes to the official CorrBlock, undone when the block ends:
      - corr divides the fresh matmul product in place (div_), so a level is never held twice. The
        division is the same elementwise operation on the same values, so the result is unchanged.
      - building a point-map CorrBlock (mode="nearest", only made in forward_window_unified's loop)
        first empties the pyramid of the previous one, which the loop no longer reads once it builds a
        new one (pm_corr_fn is replaced and only used right after). The previous block is tracked by a
        weak reference, so nothing outlives its window.
    Yields a dict with the number of point-map pyramids emptied early.
    """
    import inspect
    import weakref

    import torch
    from track4world.nets.blocks import CorrBlock

    # corr below repeats the pinned commit's body; refuse to patch a CorrBlock that differs from it.
    corr_source, init_source = inspect.getsource(CorrBlock.corr), inspect.getsource(CorrBlock.__init__)
    expected = ("corr = fmap1.transpose(2, 3) @ fmap2", "corr = corr.permute(0, 2, 3, 1, 4, 5)",
                "return corr / torch.sqrt(torch.tensor(dim)).to(corr.dtype)")
    if (not all(line in corr_source for line in expected)
            or "self, fmap1, fmap2, corr_levels, corr_radius, mode='area', save_fmap=False" not in init_source
            or "corr = CorrBlock.corr(fmap1, fmap2, 1)" not in init_source):
        raise RuntimeError("CorrBlock differs from the pinned Track4World commit; lean_corr_blocks would not "
                           "keep its results")

    original_corr = CorrBlock.__dict__["corr"]  # the staticmethod object, put back as it was
    original_init = CorrBlock.__dict__["__init__"]
    stats = dict(pm_pyramids_emptied=0)
    last_point_map = [None]  # weak reference to the latest point-map CorrBlock

    def corr(fmap1, fmap2, num_head):
        """CorrBlock.corr with the scaling done in place on the matmul product."""
        batch, dim, h1, w1 = fmap1.shape
        h2, w2 = fmap2.shape[2:]
        fmap1 = fmap1.view(batch, num_head, dim // num_head, h1 * w1)
        fmap2 = fmap2.view(batch, num_head, dim // num_head, h2 * w2)
        corr = fmap1.transpose(2, 3) @ fmap2
        corr = corr.reshape(batch, num_head, h1, w1, h2, w2)
        corr = corr.permute(0, 2, 3, 1, 4, 5)
        return corr.div_(torch.sqrt(torch.tensor(dim)).to(corr.dtype))

    def init(self, fmap1, fmap2, corr_levels, corr_radius, mode="area", save_fmap=False):
        if mode == "nearest":
            previous = last_point_map[0]() if last_point_map[0] is not None else None
            if previous is not None and previous.corr_pyramid:
                previous.corr_pyramid.clear()
                stats["pm_pyramids_emptied"] += 1
            last_point_map[0] = weakref.ref(self)
        original_init(self, fmap1, fmap2, corr_levels, corr_radius, mode=mode, save_fmap=save_fmap)

    progress.event("lean_corr_blocks", "CorrBlock.corr scales in place and each point-map CorrBlock empties "
                   "the previous one's pyramid first (same values, lower tracker peak)")
    CorrBlock.corr = staticmethod(corr)
    CorrBlock.__init__ = init
    try:
        yield stats
    finally:
        CorrBlock.corr = original_corr
        CorrBlock.__init__ = original_init


def relative_poses(poses):
    """Convert DA3 camera-to-world estimates to OpenCV camera 0 coordinates."""
    poses = np.asarray(poses, dtype=np.float64)
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite camera pose")
    return (np.linalg.inv(poses[0]) @ poses).astype(np.float32)


def pose_motion(c2w):
    """Largest translation in meters and rotation in degrees from the reference camera."""
    distance = np.linalg.norm(c2w[:, :3, 3], axis=1)
    rot = c2w[:, :3, :3].astype(np.float64)
    skew = rot - rot.transpose(0, 2, 1)
    sine = np.linalg.norm(skew[:, [2, 0, 1], [1, 2, 0]], axis=1) / 2
    cosine = (np.trace(rot, axis1=1, axis2=2) - 1) / 2
    angle = np.rad2deg(np.arctan2(sine, cosine))
    return dict(max_translation_m=float(distance.max()), max_rotation_deg=float(angle.max()))


def full_run_poses(poses_by_query, log):
    """Express the full-run pose batches in camera 0 using an observed boundary motion."""
    full = poses_by_query[0].copy()
    if len(full) > DA3_BATCH:
        # With the shared 200-frame cap there is only one boundary. The 1/3
        # suffix contains both neighboring images in its first DA3 batch.
        t0 = min(t for t in poses_by_query if t > 0)
        i = DA3_BATCH - t0
        overlap = poses_by_query[t0]
        step = np.linalg.solve(overlap[i - 1].astype(np.float64), overlap[i])
        boundary_pose = full[DA3_BATCH - 1] @ step
        alignment = boundary_pose @ np.linalg.inv(full[DA3_BATCH].astype(np.float64))
        full[DA3_BATCH:] = alignment @ full[DA3_BATCH:]
        log["pose_batch_alignment"] = dict(
            boundary_frame=DA3_BATCH, overlap_query_frame=t0,
            transform_applied_to_second_batch=alignment.tolist())
    return full


def to_world(points, c2w):
    """Apply each target camera's pose to (T,N,3) OpenCV camera-space samples."""
    return points @ c2w[:, :3, :3].transpose(0, 2, 1) + c2w[:, None, :3, 3]


def pixel_intrinsics(normalized, size):
    """utils3d places pixel centers at ((x+0.5)/W, (y+0.5)/H) for depth_to_points."""
    w, h = size
    uv_to_pixels = np.array([[w, 0, -0.5], [0, h, -0.5], [0, 0, 1]], dtype=np.float32)
    return uv_to_pixels @ normalized


def dense_geometry(geometry, frames):
    from track3d_data import nearest_resize, scale_intrinsics
    import cv2

    T, H, W, _ = frames.shape
    scale = min(1., 336 / W, 336 / H)
    w, h = int(W * scale), int(H * scale)
    normalized = geometry["intrinsics"][0].float().cpu().numpy()
    intrinsics = pixel_intrinsics(normalized, (W, H))
    if intrinsics.shape != (T, 3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("Invalid per-frame intrinsics")
    depths = nearest_resize(geometry["points"][0, ..., 2].float().cpu().numpy(), w, h)
    mask = nearest_resize(geometry["mask"][0].cpu().numpy(), w, h)
    depths = np.where(mask & np.isfinite(depths) & (depths > 0), depths, 0)
    video = np.empty((T, 3, h, w), dtype=np.float16)
    for t, frame in enumerate(frames):
        rgb = cv2.resize(frame.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        video[t] = rgb.transpose(2, 0, 1) / 255
    return intrinsics, dict(depths=depths, video=video,
                            intrinsics=scale_intrinsics(intrinsics, (W, H), (w, h)))


def infer_suffix(model, frames, xy, keep_geometry, snapped, progress, t0, all_pixels=False):
    """One 3d_ff pass over `frames` (the clip from query frame t0 on), read at first-frame pixels xy.

    all_pixels (rgb_box_all): xy is every pixel of the first frame, so the maps are reshaped
    (pixel_maps), and DA3 runs in sub-chunks (da3_subchunks) during infer.
    """
    import torch

    T, H, W, _ = frames.shape
    batches = [min(DA3_BATCH, T - k) for k in range(0, T, DA3_BATCH)]
    progress.event("da3_batches", f"query frame {t0}: {T} frames in DA3 batches of {batches}",
                   query_frame=t0, batches=batches)
    with progress.stage("infer", query_frame=t0, frames=T, width=W, height=H, queries=len(xy),
                        includes="DA3 depth and camera, then 3d_ff tracking") as entry:
        rgbs = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device="cuda", dtype=torch.float32)
        chunks = da3_subchunks(model, T, (W, H), progress) if all_pixels else contextlib.nullcontext()
        lean = lean_corr_blocks(progress) if all_pixels else contextlib.nullcontext()
        with chunks as da3, lean as corr_stats, torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                (geometry, motion), cache = model.infer(
                    rgbs, iters=SETTINGS["inference_iters"], sw=None, is_training=False, tracking3d=True,
                    force_projection=SETTINGS["force_projection"], use_da3_focal=SETTINGS["use_da3_focal"])
        del cache, rgbs
        torch.cuda.synchronize()  # so the stage's seconds cover the GPU work
        entry["maps"] = {key: [list(motion[key].shape), str(motion[key].dtype)]
                         for key in ("flow_2d", "flow_3d", "visconf_maps_e")}
        if all_pixels:
            entry.update(da3.summary(time.monotonic()))
            entry.update(corr_stats)
    sample = pixel_sample if snapped else bilinear_sample
    with progress.stage("sample", query_frame=t0, queries=len(xy),
                        sampler="pixel_maps (every pixel)" if all_pixels else sample.__name__,
                        geometry=keep_geometry):
        xyz = motion["flow_3d"][0]
        uv = motion["flow_2d"][0].permute(0, 2, 3, 1)
        visconf = motion["visconf_maps_e"][0].permute(0, 2, 3, 1)
        if xyz.shape != (T, H, W, 3) or uv.shape != (T, H, W, 2) or visconf.shape != uv.shape:
            raise ValueError(f"Unexpected 3d_ff maps for {T} frames: {xyz.shape}, {uv.shape}, {visconf.shape}")
        poses = geometry["camera_poses"].float().cpu().numpy()
        if poses.shape != (T, 4, 4):
            raise ValueError(f"Unexpected pose shape {poses.shape}")
        if geometry.get("metric_scale") is None:
            raise ValueError("DA3 did not return the scale needed for metric output")
        if all_pixels:
            del xyz, uv, visconf  # pixel_maps releases each map once it is on the host
            return (*pixel_maps(motion, xy, (W, H)), relative_poses(poses),
                    dense_geometry(geometry, frames) if keep_geometry else None)
        return (sample(uv, xy), sample(xyz, xy), sample(visconf, xy, product=True)[..., 0],
                relative_poses(poses), dense_geometry(geometry, frames) if keep_geometry else None)


def non_finite_mask(arrays, bad=None):
    """(T, N) bool of the samples with a non-finite value in any of `arrays` ((T, N) or (T, N, C)),
    or'ed into `bad` when given. Built one frame at a time, so no full-size temporary is made."""
    if bad is None:
        bad = np.zeros(arrays[0].shape[:2], bool)
    for t in range(len(bad)):
        for a in arrays:
            finite = np.isfinite(a[t])
            bad[t] |= ~(finite.all(axis=1) if finite.ndim > 1 else finite)
    return bad


def mark_non_finite(bad, coords, conf, queries, size, log, progress):
    """rgb_box_all: keep a few non-finite samples instead of losing the run to one bad pixel.

    bad (T, N) marks the samples with a non-finite 2D position, camera or world point or
    confidence (non_finite_mask; nothing here divides by z). Every box pixel is a query here,
    including the outermost rows and columns that the 4 px grids never read. If at most
    NON_FINITE_LIMIT of all samples are bad, they become NaN in every array of `coords` (in place)
    and get conf 0, hence vis 0; more means something is structurally wrong, and the run stops as
    in every other mode. log["non_finite"] and a non_finite event record the counts either way
    (zeros when there are none). size is the box (W, H); the queries are its pixel centres.
    """
    N = bad.shape[1]
    count = int(np.count_nonzero(bad))
    frames_bad = np.flatnonzero(bad.any(axis=1))
    tracks_bad = bad.any(axis=0)
    width, height = size
    x, y = queries[:, 1], queries[:, 2]
    # Distance of a pixel centre from the box edge, which lies half a pixel beyond the outermost centres.
    border = np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y)) + 0.5 <= BORDER_PX
    record = log["non_finite"] = dict(
        samples=count, share=float(f"{count / bad.size:.4g}"), tracks_any=int(np.count_nonzero(tracks_bad)),
        tracks_at_query_frame=int(np.count_nonzero(bad[queries[:, 0].astype(int), np.arange(N)])),
        border_tracks=int(np.count_nonzero(tracks_bad & border)), first_frames=frames_bad[:5].tolist(),
        limit=NON_FINITE_LIMIT,
        note=f"samples with a non-finite 2D position, camera or world point or confidence; up to limit (a share of "
             f"all samples) they are NaN in every coordinate array with vis and conf 0, above it the run stops; "
             f"border_tracks: bad tracks whose query lies within {BORDER_PX} px of the box edge; first_frames: "
             f"the first frame indices with bad samples")
    message = (f"{count} of {bad.size} samples ({100 * count / bad.size:.3g}%) non-finite in {record['tracks_any']} "
               f"tracks ({record['tracks_at_query_frame']} at their query frame, {record['border_tracks']} within "
               f"{BORDER_PX} px of the box edge), first frames {record['first_frames']}")
    if count > NON_FINITE_LIMIT * bad.size:
        progress.event("non_finite", f"{message}; more than {NON_FINITE_LIMIT:.0%}, the run stops")
        raise ValueError(f"Nonfinite sparse trajectory or visibility score: {message}, "
                         f"more than {NON_FINITE_LIMIT:.0%} of all samples")
    for t in frames_bad:
        for a in coords:
            a[t, bad[t]] = np.nan
        conf[t, bad[t]] = 0
    progress.event("non_finite", message + ("; marked NaN with vis and conf 0" if count else ""))


def run_one(frames, model, log, progress, queries, snapped, dense, all_pixels=False):
    """Track queries [t, x, y] in model pixels, one 3d_ff pass per distinct query frame.

    The dense maps are read at each query's own pixel when the queries were snapped to pixel
    centres (box modes), otherwise sampled bilinearly. Dense runs keep their tracks in tracks.npz
    only, so result.npz stays small. all_pixels (rgb_box_all): the queries are every pixel of frame 0,
    so the single pass's arrays are the tracks (no second copy), and its DA3 sub-chunks already
    share one world frame (DA3Subchunks), so full_run_poses' batch join is skipped. A few
    non-finite samples are marked instead of raising (mark_non_finite); the poses stay strict.
    """
    T, H, W, _ = frames.shape
    times = queries[:, 0].astype(int)
    N = len(queries)
    if all_pixels and times.any():
        raise ValueError("all-pixel runs query frame 0 only")
    if not all_pixels:
        uv = np.empty((T, N, 2), np.float32)
        cam = np.empty((T, N, 3), np.float32)
        conf = np.zeros((T, N), np.float32)
    poses_by_query = {}
    log.update(queries=N, size=[W, H], suffixes=[])
    for t0 in np.unique(times).tolist():
        selected = times == t0
        entry = dict(query_frame=t0, frames=T - t0, queries=int(selected.sum()))
        log["suffixes"].append(entry)
        start = time.monotonic()
        xy, xyz, score, poses, first = infer_suffix(model, frames[t0:], queries[selected, 1:], t0 == 0,
                                                    snapped, progress, t0, all_pixels)
        entry.update(pose_motion(poses), seconds=round(time.monotonic() - start, 2))
        poses_by_query[t0] = poses
        if t0 == 0:
            K, geometry = first
        if all_pixels:  # the pass from frame 0 holds every track at every frame
            uv, cam, conf = xy, xyz, score
            continue
        uv[t0:, selected] = xy
        cam[t0:, selected] = xyz
        conf[t0:, selected] = score
        uv[:t0, selected] = xy[0]
        cam[:t0, selected] = xyz[0]

    with progress.stage("poses_and_world", frames=T, query_frames=sorted(poses_by_query)) as stage:
        if all_pixels:
            log["pose_batch_alignment_skipped"] = (
                "frame 0 is the only query frame, and DA3Subchunks already moved every DA3 sub-chunk, across "
                "get_fmaps' 128-frame batches too, into the first sub-chunk's world through overlap frames")
            progress.event("pose_batch_alignment_skipped", log["pose_batch_alignment_skipped"])
            c2w = poses_by_query[0]
            if not np.isfinite(c2w).all():
                raise ValueError("Nonfinite camera pose")
            # Bad samples become NaN in cam already here, so that to_world meets no inf.
            bad = non_finite_mask((uv, cam, conf))
            for t in np.flatnonzero(bad.any(axis=1)):
                cam[t, bad[t]] = np.nan
        else:
            c2w = full_run_poses(poses_by_query, log)
        if "pose_batch_alignment" in log:
            progress.event("pose_batch_alignment", f"frames from {DA3_BATCH} on joined to the first DA3 batch "
                           f"through query frame {log['pose_batch_alignment']['overlap_query_frame']}")
        log["full_run_pose_motion"] = pose_motion(c2w)
        world = to_world(cam, c2w)
        for t0 in poses_by_query:
            selected = times == t0
            world[:t0, selected] = world[t0, selected]

        if all_pixels:
            mark_non_finite(non_finite_mask((world,), bad), (uv, cam, world), conf, queries, (W, H), log, progress)
            del bad
        elif not all(np.isfinite(a).all() for a in (uv, cam, world, conf)):
            raise ValueError("Nonfinite sparse trajectory or visibility score")
        stage["host_rss_peak_gb"] = host_rss_peak_gb()  # after tracking
    vis = (conf > SETTINGS["visibility_threshold"]).astype(np.float32)
    tracks = dict(queries=queries, tracks2d=uv, tracks3d_cam=cam, tracks3d_world=world,
                  track_depth=cam[..., 2], vis=vis, conf=conf, c2w=c2w, intrinsics=K)
    geometry["extrinsics"] = np.linalg.inv(c2w)
    if not dense:
        geometry.update(coords=world, visibs=vis[..., None])
    return tracks, geometry


def principal_point(saved, data):
    """Where the saved K's principal point lies against the recorded camera's, for log.json.

    infer centres the principal point on the model input, which for a box run is the box centre,
    often 100-200 px from the recorded principal point. flow_3d unprojects with that K, so the
    saved 2D tracks, 3D tracks and K agree with each other up to half a pixel, but a point at
    depth Z sits offset / f * Z off in X and Y from where the recorded camera (LiDAR, other
    methods) puts it. The half pixel: infer unprojects pixel x at uv x / W (principal point at
    pixel W / 2), while the saved K and result.npz follow utils3d's (x + 0.5) / W (pixel_intrinsics,
    principal point at W / 2 - 0.5), so tracks3d_cam reprojects with the saved K 0.5 px left of and
    above tracks2d (about 0.2 mm at f 1400 px and Z 0.5 m). It is kept so that K stays the same
    in every mode. Both principal points are compared in the pixels of the saved K (full frame for
    box runs).
    """
    from track3d_data import scale_intrinsics

    box = "box" in data
    K = np.asarray(saved["intrinsics"], np.float64)
    if box:  # recorded K in model pixels of the box, moved to full-frame pixels like the saved K
        recorded = scale_intrinsics(data["intrinsics"], data["size"], data["box_size"]).astype(np.float64)
        recorded[:, :2, 2] += np.asarray(data["box"][:2], np.float64)
    else:
        recorded = scale_intrinsics(data["intrinsics"], data["size"], saved["size"]).astype(np.float64)
    offset = np.median(K[:, :2, 2] - recorded[:, :2, 2], axis=0)
    shift = offset / np.median(K[:, [0, 1], [0, 1]], axis=0)
    queries = saved["queries"]
    depth = np.asarray(saved["tracks3d_cam"][queries[:, 0].astype(int), np.arange(len(queries)), 2], np.float64)
    depth = depth[np.isfinite(depth) & (depth > 0)]
    z = float(np.median(depth)) if depth.size else None
    return dict(
        note=("Principal point at the box centre, not the recorded one: tracks3d_cam/world X, Y differ "
              "from the recorded camera's by shift_per_m_depth * Z (the saved 2D, 3D and K are consistent "
              "up to 0.5 px: tracks3d_cam reprojects with this K 0.5 px left of and above tracks2d, because "
              "infer unprojects pixel x at x / W and K follows (x + 0.5) / W)"
              if box else "Principal point at the centre of the model input"),
        pixels="full frame" if box else "model input",
        saved_px=np.round(np.median(K[:, :2, 2], axis=0), 2).tolist(),
        recorded_px=np.round(np.median(recorded[:, :2, 2], axis=0), 2).tolist(),
        offset_px=np.round(offset, 2).tolist(), shift_per_m_depth=np.round(shift, 4).tolist(),
        median_query_depth_m=None if z is None else round(z, 3),
        shift_at_median_depth_cm=None if z is None else np.round(shift * z * 100, 2).tolist())


def write_overlay(frames, tracks, path, fps, trail=8):
    import cv2

    T, H, W, _ = frames.shape
    qframe, qx = tracks["queries"][:, :2].T
    hue = (qx - qx.min()) / (np.ptp(qx) + 1e-6) * 170
    hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], 1).astype(np.uint8)[None]
    colors = [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]
    # rgb_box_all keeps a few non-finite samples as NaN (vis 0): such a point is not drawn and a trail
    # starts after it, so NaN is never cast to int. Other modes have finite tracks only.
    finite = np.isfinite(tracks["tracks2d"]).all(axis=2)
    tmp = path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise OSError(f"Could not open video writer for {tmp}")
    try:
        for t in range(T):
            img = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
            for n in np.flatnonzero((qframe <= t) & (tracks["vis"][t] > 0.5) & finite[t]):
                start = max(int(qframe[n]), t - trail)
                gaps = np.flatnonzero(~finite[start:t + 1, n])
                if gaps.size:
                    start += int(gaps[-1]) + 1
                pts = tracks["tracks2d"][start:t + 1, n].round().astype(np.int32)
                if len(pts) > 1:
                    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, colors[n], 1, cv2.LINE_AA)
                cv2.circle(img, tuple(map(int, pts[-1])), 2, colors[n], -1, cv2.LINE_AA)
            writer.write(img)
    finally:
        writer.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", str(path)], check=True)
    tmp.unlink()


def save_outputs(out_dir, data, frames, tracks, geometry, mode, overlay, progress):
    from run_log import track_statistics
    from track3d_data import compact_tracks, crop_to_full_frame, overlay_subset

    size = (frames.shape[2], frames.shape[1])
    orig = data["orig_size"]
    if MODES[mode].get("all_pixels") and size == tuple(orig):
        # The model saw the recorded box, so model and orig_size pixels coincide; to_size would only
        # add float64 copies of 132-150 M points. crop_to_full_frame copies both keys anyway.
        tracks2d_orig = tracks["tracks2d"]
    else:
        tracks2d_orig = to_size(tracks["tracks2d"], size, orig).astype(np.float32)
    tracks.update(tracks2d_orig=tracks2d_orig,
                  frame_idx=data["frame_idx"], timestamps=data["timestamps"], fps=np.float32(data["fps"]),
                  size=np.array(size), orig_size=np.array(orig), mode=mode,
                  settings=json.dumps(mode_settings(mode)))
    # Model pixels so far (orig_size is the recorded box). A box run's saved tracks move to the full
    # frame, through recorded box pixels when the model saw the box resized, while the overlay
    # below stays on the model frames.
    with progress.stage("full_frame", box="box" in data, model_size=list(size)):
        saved = (crop_to_full_frame(tracks, data["box"], data["full_size"], model_size=size)
                 if "box" in data else tracks)
    with progress.stage("track_stats"):
        # Saved queries are in `size` pixels and tracks2d_orig in orig_size pixels; both are the
        # full frame after crop_to_full_frame, otherwise the queries are moved there.
        queries = np.array(saved["queries"], np.float32, copy=True)
        queries[:, 1:] = to_size(queries[:, 1:], saved["size"], saved["orig_size"])
        stats = progress.runlog.log["track_stats"] = track_statistics(
            queries, saved["tracks2d_orig"], saved["vis"], saved["orig_size"], tracks3d=saved["tracks3d_cam"])
        bad = progress.runlog.log.get("non_finite")  # rgb_box_all only (mark_non_finite)
        if bad is not None:
            # track_statistics' max and comparisons are not NaN-aware, so say how far these tracks can bias it.
            stats["non_finite_tracks"] = dict(
                tracks=bad["tracks_any"], share=float(f"{bad['tracks_any'] / max(stats['tracks'], 1):.4g}"),
                note="tracks with NaN samples (log non_finite, vis 0 there). per_query_frame counts them as not "
                     "moving in moving_share and, when NaN in the last frame, as inside the frame in "
                     "off_frame_share_last, so both can be low by up to this share; step_px covers only the other "
                     "tracks, the other percentiles leave out tracks that are NaN at the frames they read, and "
                     "non_finite counts coordinates (2 per sample)")
        pp = progress.runlog.log["principal_point"] = principal_point(saved, data)
        progress.event("principal_point", f"saved K principal point {pp['offset_px']} px from the recorded one "
                       f"({pp['pixels']} pixels), 3D X/Y shift {pp['shift_at_median_depth_cm']} cm at the median "
                       f"query depth {pp['median_query_depth_m']} m")
    with tempfile.TemporaryDirectory(dir=out_dir) as staging:
        staging = Path(staging)
        dense = MODES[mode].get("dense", False)
        with progress.stage("write tracks.npz", half_precision=dense) as entry:
            np.savez_compressed(staging / "tracks.npz", **(compact_tracks(saved) if dense else saved))
            entry.update(bytes=(staging / "tracks.npz").stat().st_size, host_rss_peak_gb=host_rss_peak_gb())
        with progress.stage("write result.npz") as entry:
            np.savez_compressed(staging / "result.npz", **geometry)
            entry.update(bytes=(staging / "result.npz").stat().st_size, host_rss_peak_gb=host_rss_peak_gb())
        if overlay:
            ids = overlay_subset(len(tracks["queries"]))  # every track of a sparse run
            with progress.stage("write overlay.mp4", tracks=len(ids), width=size[0], height=size[1]) as entry:
                shown = {k: tracks[k][ids] if k == "queries" else tracks[k][:, ids]
                         for k in ("queries", "tracks2d", "vis")}
                write_overlay(frames, shown, staging / "overlay.mp4", data["fps"])
                entry.update(bytes=(staging / "overlay.mp4").stat().st_size, host_rss_peak_gb=host_rss_peak_gb())
        for path in staging.iterdir():
            path.replace(out_dir / path.name)
    progress.runlog.log["host_rss_peak_gb"] = host_rss_peak_gb()  # after saving


def to_json(value):
    """json.dump fallback: numpy scalars and arrays in log fields become plain values."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def write_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False, default=to_json)
        f.write("\n")
    os.replace(f.name, path)


def update_summary(path, row):
    """Put a run's log into summary.json, replacing an earlier row of the same clip and mode in place."""
    rows = json.loads(path.read_text()) if path.exists() else []
    merged = {(r.get("clip"), r.get("mode")): r for r in rows}
    merged[(row["clip"], row["mode"])] = row
    write_json(path, list(merged.values()))


class Progress:
    """A run's RunLog whose stages also rewrite log.json when they end, so a killed run leaves its log."""

    def __init__(self, runlog, path):
        self.runlog, self.path = runlog, path
        self.event = runlog.event
        self.peak_bytes = 0  # GPU peak of the run before the latest reset_peak
        self.save()

    @contextlib.contextmanager
    def stage(self, name, **fields):
        try:
            with self.runlog.stage(name, **fields) as entry:
                yield entry
        finally:
            self.save()

    def save(self):
        write_json(self.path, self.runlog.log)

    def reset_peak(self):
        """Fold the GPU peak since the last reset into the run's, then restart torch's peak statistics
        (rgb_box_all, so that each DA3 sub-chunk reports its own peak)."""
        import torch

        self.peak_bytes = max(self.peak_bytes, torch.cuda.max_memory_allocated())
        torch.cuda.reset_peak_memory_stats()

    def peak_gb(self):
        """The run's GPU peak across every reset_peak."""
        import torch

        return round(max(self.peak_bytes, torch.cuda.max_memory_allocated()) / 2**30, 2)


def log_warning(progress, message, category, filename, lineno, file=None, line=None):
    """warnings.showwarning during a run: each Python warning shown becomes a log event."""
    text = f"{category.__name__}: {message} ({os.path.basename(filename)}:{lineno})"
    progress.runlog.log.setdefault("warnings", []).append(text)
    progress.event("warning", text)


def print_summary(rows):
    print(f"\n{'clip':11s} {'mode':17s} {'status':7s} {'frames':>6s} {'fps':>6s} "
          f"{'infer_s':>8s} {'peak_gb':>8s}  error")
    for r in rows:
        print(f"{r['clip']:11s} {r['mode']:17s} {r['status']:7s} {r.get('frames', ''):>6} "
              f"{r.get('fps', ''):>6} {r.get('infer_s', ''):>8} {r.get('peak_gb', ''):>8}  "
              f"{r.get('error', '')[:100]}")


def main():
    args = parse_args()
    import torch

    sys.path.insert(0, str(args.common_dir.resolve()))
    from run_log import RunLog
    from track3d_data import has_crop

    code_paths = [Path(__file__).resolve(), args.common_dir / "track3d_data.py", args.common_dir / "run_log.py"]
    summary_path = args.out_dir / "summary.json"
    rows, model = [], None
    jobs = [(clip, mode) for clip in args.clips for mode in args.modes
            if not MODES[mode].get("box") or has_crop(args.data_dir / clip)]
    for clip in args.clips:
        for mode in args.modes:
            if (clip, mode) not in jobs:
                print(f"{clip}/{mode}: no box crop for this clip (common/export_crops.py), skipped")
    for i, (clip, mode) in enumerate(jobs, 1):
        out_dir = args.out_dir / clip / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "log.json"
        tag = f"[{i}/{len(jobs)}] {clip}/{mode}"
        files = ["tracks.npz", "result.npz"] + ([] if args.no_overlay else ["overlay.mp4"])
        old = json.loads(log_path.read_text()) if log_path.exists() else {}
        if old.get("status") == "ok" and all((out_dir / name).is_file() for name in files):
            print(f"{tag}: already done, skipped")
            rows.append(old)
            update_summary(summary_path, old)
            continue

        settings = mode_settings(mode)
        box = bool(settings.get("box"))
        all_pixels = bool(settings.get("all_pixels"))
        log = dict(clip=clip, mode=mode, status="running", settings=settings, checkpoint=str(args.ckpt),
                   scale="Monocular DA3 metric estimate in meters",
                   intrinsics_used=("Full-run infer intrinsics, DA3 mean focal"
                                    + (" of the first DA3 sub-chunk, " if all_pixels else ", ")
                                    + ("principal point at the box centre, not the recorded one (see principal_point)"
                                       if box else "centered principal point")),
                   coordinates="flow_3d[t] is in target OpenCV camera t. All groups use full-run c2w relative to frame 0. "
                               + ("DA3 sub-chunks are chained through their overlap frames, across the 128-frame "
                                  "batches too." if all_pixels else
                                  "At the DA3 batch boundary the 1/3 suffix supplies the frame 127 to 128 relative pose."),
                   visibility=("Visconf channel product at each track's own pixel. " if all_pixels else
                               "Visconf channel product at the snapped query's own pixel. " if box else
                               "Bilinear sample of the visconf channel product. ")
                              + "Visible above 0.5. Zero before query.",
                   da3_chunking=("Each DA3 call of get_fmaps (batches of up to 128 frames) runs in sub-chunks of at most "
                                 "64 frames (48, 32, 16 after out-of-memory errors) that repeat the previous sub-chunk's "
                                 "last frame. Every sub-chunk's points, point maps, world points and pose translations "
                                 "are rescaled to the first sub-chunk's normalisation, its poses and world points are "
                                 "moved into the first sub-chunk's world through the repeated frame, and infer applies "
                                 "the first sub-chunk's scale and focal (DA3Subchunks; da3_subchunk stages)."
                                 if all_pixels else
                                 "get_fmaps concatenates independent DA3 batches of up to 128 frames without pose "
                                 "registration. infer restores the last batch's scale and focal across the suffix."))
        runlog = RunLog(log, code_paths)
        progress = Progress(runlog, log_path)  # log.json with status "running"
        start = time.monotonic()
        try:
            with warnings.catch_warnings():
                warnings.showwarning = functools.partial(log_warning, progress)
                log["gpu"] = torch.cuda.get_device_name(0)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                if model is None:
                    with progress.stage("build_model", checkpoint=str(args.ckpt)):
                        model = build_model(args.repo_dir, args.ckpt).cuda()
                clip_dir = args.data_dir / clip
                with progress.stage("load_clip", fps=settings["target_fps"], max_frames=settings["max_frames"],
                                    crop=box) as entry:
                    data, frames, source = load_inputs(clip_dir, clip, settings, log)
                    entry.update(frames=len(frames), source_size=list(source),
                                 model_size=[frames.shape[2], frames.shape[1]], box=log.get("box"))
                log["frame_size"] = [frames.shape[2], frames.shape[1]]
                log.update(frames=len(frames), fps=round(float(data["fps"]), 3))
                with progress.stage("queries", query_step=settings.get("query_step"), snapped=box) as entry:
                    queries, snap = run_queries(clip_dir, data, frames, settings)
                    entry["queries"] = len(queries)
                info = log["model_input"] = model_input(data, frames, source, queries, settings, snap)
                progress.event("model_input", f"{info['width']}x{info['height']} from {info['source_size']}, "
                               f"aspect change {info['aspect_change_percent']}%",
                               scale_x=info["scale_x"], scale_y=info["scale_y"])
                progress.event("queries", f"{info['queries']} queries at frames {info['query_frames']} "
                               f"(Stray {info['query_frame_numbers']})", per_query_frame=info["queries_per_frame"])
                if snap is not None:
                    progress.event("query_snap", f"snapped to model pixel centres: median "
                                   f"{snap['median_recorded_px']}, max {snap['max_recorded_px']} recorded px, "
                                   f"{snap['duplicates']} duplicates", **snap)
                infer_start = time.monotonic()
                tracks, geometry = run_one(frames, model, log, progress, queries, box, settings.get("dense", False),
                                           all_pixels)
                log["infer_s"] = round(time.monotonic() - infer_start, 2)
                save_outputs(out_dir, data, frames, tracks, geometry, mode, not args.no_overlay, progress)
                del data, frames, tracks, geometry
            log["status"] = "ok"
        except Exception as e:
            log.update(status="error", error=repr(e), traceback=traceback.format_exc())
            # Innermost failed stage first; a DA3 sub-chunk that ran out of memory and was retried
            # smaller (rgb_box_all) did not end the run.
            failed = [s["name"] for s in log["stages"] if not s.get("ok", True) and "recovered" not in s]
            if isinstance(e, torch.cuda.OutOfMemoryError) and all_pixels:
                # As the user asked: split DA3 if possible, otherwise record and skip. log["oom"] (from
                # da3_subchunks) says where.
                log["status"] = "oom"
                progress.event("oom", str(e)[:500], stage=log.get("oom", {}).get("stage", failed[0] if failed else None),
                               next="none: rgb_box_all only splits DA3 into smaller sub-chunks, so the run stops here")
            elif isinstance(e, torch.cuda.OutOfMemoryError):
                progress.event("oom", str(e)[:500], stage=failed[0] if failed else None,
                               next="none: this runner has no chunking or retry, so the run stops here")
            else:
                progress.event("error", repr(e)[:500], stage=failed[0] if failed else None)
        log["total_s"] = round(time.monotonic() - start, 2)
        if torch.cuda.is_available():
            log["peak_gb"] = progress.peak_gb()
        runlog.finish(out_dir)
        if all_pixels and "peak_gb" in log and "torch_peak_so_far_gb" in log:
            # finish() reads torch's peak, which reset_peak restarted at the last DA3 sub-chunk
            log["torch_peak_so_far_gb"] = log["peak_gb"]
        write_json(log_path, log)
        rows.append(log)
        update_summary(summary_path, log)
        print(f"{tag}: {log['status']} in {log['total_s']} s {log.get('error', '')}")

    print_summary(rows)
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    sys.exit(main())

"""Run the video-only TraceAnything comparison on the shared track3d clips.

load_clip selects up to 200 frames at a target 10 fps at 960x720. As in
scripts/infer.py::_load_images, PIL resizes the long side to 512, crops at the
top left to multiples of 16 (512x384 here), then ToTensor and Normalize map
selected RGB views to [-1, 1]. Use at most 40 evenly spaced views including the
query frames and both endpoints. time_step is k/(T-1) on the full clip.

The official _build_model_from_cfg loads configs/eval.yaml and the checkpoint.
Its flash_attention setting selects PyTorch Flash SDPA with bfloat16 attention.
Call model.forward(views) at the official precision. Its global head returns
ctrl_pts3d and ctrl_conf for ten controls (poly_degree=10). Like scripts/view.py, use
evaluate_bspline_conf with its cubic, clamped knots. Sample controls bilinearly
at each query pixel, then evaluate at every known frame time (0 for a singleton).
For dense geometry evaluate each selected view at its own input time. The model
also predicts timestamps, which the official forward uses for its dense track_pts3d.

The official viewer combines the global heads from all views in one scene.
We interpret this space as the first camera's OpenCV frame, fixed on the tripod.
Fit fx, fy, cx, cy to confident pixels of that first map. Projection uses this
one matrix throughout. Tracks and depths retain the model's nonmetric units.
Visibility starts at the query and carries no occlusion information.

rgb_box512_dense and rgb_box704_dense (optional, clips with a box only: pen, shoelace) give the
model the clip's box (BOXES and load_clip(crop=True) in common/track3d_data.py) resized so that its
long side is 512 or 704 pixels and both sides are multiples of 16 (box_model_size; the patch
embedding asserts W >= H and multiples of 16): pen 1408x832 becomes 512x304 or 704x416, shoelace
1088x1024 512x480 or 704x656. load_clip resizes the box (bicubic) and the model receives these
frames as they are, without preprocess_frames. The queries are every 4 recorded box pixels at the
reference query frames, moved to model pixels and snapped to the nearest model pixel centre: each
query reads its own pixel's controls, because interpolating between pixels would average pen and
table trajectories at the pen's edges, and the snapped position is saved as the query.
crop_to_full_frame(model_size=...) moves the queries, the 2D tracks and the intrinsics from model
pixels to full-frame pixels.

rgb_box_all (optional, clips with a box only) gives the model the recorded box (preprocessing must
leave every pixel unchanged, which is checked) and tracks every pixel of frame 0 and no other query
frame: all W x H pixel centres in row-major order (dense_queries with step 1; pen 1,171,456 and
shoelace 1,114,112 tracks). Like the resized box modes, it starts with 40 views and falls back to
30, then 20 if they do not fit in GPU memory. Each query reads its own pixel of view 0's control
field, taken as a reshape of the field after checking the query order. The official B-spline
evaluator builds a [frames, controls, 3, points] product before summing, so the curves are
evaluated SPLINE_POINT_CHUNK points at a time. The host arrays stay float32 (tracks.npz stores the
HALF_PRECISION_KEYS as float16, as for every dense run).
rgb_box_all also reads the outermost pixel rows and columns, which the 4 px grids never read. A
sample whose 3D point or confidence is non-finite, whose z is not positive or whose projection
overflows does not stop the run: it keeps NaN in every coordinate (2D, 3D, depth) with vis and conf
0, and log["non_finite"] counts these samples (zeros when there are none). More than
NON_FINITE_MAX_SHARE of them still stops the run; the other modes stop at the first non-finite
value or z == 0, as before.

results/<clip>/<mode>/ contains tracks.npz, result.npz, overlay.mp4, log.json and gpu_trace.csv.
log.json is rewritten after every stage with status "running" until the run ends, so a killed run
still leaves a log; it holds the stages, events, every view attempt, the model input, the peak host
memory after tracking and after each saved file, and the track statistics of the saved arrays
(common/run_log.py). summary.json merges this invocation's runs, including finished runs skipped
when resuming, into the existing file by (clip, mode).
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
import traceback

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLIPS = ["pour_lid", "pen", "stir", "shoelace", "paper_fold", "shirt_fold"]
GIB = 2 ** 30
SETTINGS = dict(
    traceanything_commit="54677b5e7bf11510c2e8c917a509988ad379f8eb",
    hf_revision="51f3ea4398de240d5fe1109b6f8f8f3c7fe506a9",
    model_config="configs/eval.yaml", target_fps=10, max_frames=200,
    input_size=(960, 720), long_side=512, patch_size=16, max_views=40,
    attention="PyTorch SDPA FLASH_ATTENTION", metric=False,
    coordinate_frame="Global ctrl_pts3d interpreted as first-camera OpenCV axes, fixed tripod",
    intrinsics="First view at t=0, pinhole least squares on upper half by confidence",
    depth="Global spline Z at each selected view's input time, in model units, with zero for invalid depth",
    geometry="Nearest selected view by clip frame index (earlier on ties), RGB from the actual frame",
    visibility="One from query frame onward, zero before query, without occlusion prediction",
    confidence="Raw B-spline confidence evaluated at every frame, on the model's unbounded scale",
    time_step="Clip index divided by T-1, including both endpoints, or zero for a singleton",
    before_query="3D position, depth and projection held at query-frame values",
)
# The box resized for the model (rgb_box<L>_dense): long side L, both sides rounded to multiples of
# 16 because the patch embedding asserts W >= H and multiples of the 16-pixel patch. Starts at the
# official maximum of 40 views and falls back to 30, then 20 on out-of-memory errors.
BOX_RESIZED = dict(
    target_fps=10, dense=True, box=True, multiple=16, query_step=4, query_subsample=1, snap_queries=True,
    query_sampling="Recorded-box grid moved to model pixels and snapped to the nearest pixel centre; "
                   "each query reads its own pixel's controls and the snapped position is saved as the query",
    max_views=40, fallback_views=[30, 20])
MODES = {
    "rgb": {},
    "rgb_box512_dense": dict(BOX_RESIZED, long_side=512),
    "rgb_box704_dense": dict(BOX_RESIZED, long_side=704),
    # Recorded box input with one track per pixel of frame 0 (about 1.2 M tracks).
    "rgb_box_all": dict(
        long_side="box's longer side", input_size="recorded box, not resized", dense=True, box=True,
        all_pixels=True, query_step=1, query_frames=[0], fallback_views=[30, 20],
        queries_to_model="None: the model returns dense control fields, and each query (every pixel centre of "
                         "frame 0) reads its own pixel of view 0's field, a reshape without interpolation",
        bad_samples="Non-finite point or confidence, z <= 0 or an overflowing projection: NaN coordinates, "
                    "vis and conf 0 (log non_finite); more than 1% of all samples stops the run"),
}
REF_SIZE = (518, 392)
REF_GRID, REF_EXTRA_FRACS, REF_EXTRA_GRID, REF_MARGIN = (32, 24), (1 / 3, 2 / 3), (16, 12), 8
# Reprojection RMSE of the view-0 intrinsics fit above which the run gets a warning: the rgb runs fit
# within 1.4-3.7 px, the recorded-resolution pen box gave 75 px and unusable 2D tracks.
FIT_RMSE_WARN_PX = 5.0
PEAK_NOTE = ("torch peak memory statistics are reset at the start of the run and before and after each view "
             "attempt: peak_gb and the top-level torch_peak_so_far_gb are the run maximum, a view attempt's "
             "peak_gb is that attempt's peak, and torch_peak_so_far_gb in stages and events counts from the "
             "last reset (after the successful attempt only the model weights remain)")


def mode_settings(mode):
    """SETTINGS with a mode's own input size and query set."""
    return dict(SETTINGS, **MODES[mode])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    work = Path(os.environ.get("TRACEANYTHING_WORK", HERE / "work"))
    p.add_argument("--clips", nargs="+", default=CLIPS)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=["rgb"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "preprocessed_data")
    p.add_argument("--common-dir", type=Path, default=ROOT / "common")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")
    p.add_argument("--repo-dir", type=Path, default=work / "TraceAnything")
    p.add_argument("--ckpt", type=Path, help="Default: <repo-dir>/checkpoints/trace_anything.pt")
    p.add_argument("--no-overlay", action="store_true", help="Skip overlay.mp4")
    args = p.parse_args()
    args.ckpt = (args.ckpt or args.repo_dir / "checkpoints/trace_anything.pt").resolve()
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


def box_queries(clip_dir, d, size, step):
    """Box grid queries snapped to the model pixels of a resized box.

    The requested queries are every `step` recorded box pixels at the reference query frames. They
    are moved to model pixels of size=(W, H) and rounded to the nearest pixel centre. Returns the
    snapped queries [t, x, y] in model pixels and the snap statistics; the snap distance is measured
    in recorded pixels.
    """
    from track3d_data import dense_queries, reference_query_frames, resize_points

    box_size = tuple(int(v) for v in d["box_size"])
    width, height = size
    frames = reference_query_frames(clip_dir, d["frame_idx"])
    requested = dense_queries(len(d["frame_idx"]), box_size, step, frames=frames)
    model_xy = resize_points(requested[:, 1:], box_size, size)
    xy = np.clip(np.rint(model_xy), 0, [width - 1, height - 1]).astype(np.float32)
    snap = np.linalg.norm(resize_points(xy, size, box_size) - requested[:, 1:], axis=1)
    queries = np.column_stack([requested[:, 0], xy]).astype(np.float32)
    stats = dict(requested=int(len(requested)), snap_recorded_px_median=round(float(np.median(snap)), 3),
                 snap_recorded_px_max=round(float(snap.max()), 3),
                 snap_model_px_max=round(float(np.abs(xy - model_xy).max()), 3),
                 duplicates=int(len(queries) - len(np.unique(queries, axis=0))))
    return queries, stats


def select_views(T, query_frames, limit):
    """Start on a uniform grid and snap the closest free slots to required frames."""
    anchors = np.unique([0, T - 1, *query_frames]).astype(int)
    if T < 1 or anchors[0] < 0 or anchors[-1] >= T or len(anchors) > limit:
        raise ValueError("Required frames do not fit the view selection")
    selected = np.rint(np.linspace(0, T - 1, min(T, limit))).astype(int)
    for k in np.setdiff1d(anchors, selected):
        free = np.flatnonzero(~np.isin(selected, anchors))
        selected[free[np.argmin(np.abs(selected[free] - k))]] = k
    return np.sort(selected)


def bilinear_controls(field, xy):
    """Sample a [controls,H,W,channels] field at N pixel centers, giving [controls,N,channels]."""
    _, h, w, _ = field.shape
    x, y = np.clip(xy, [0, 0], [w - 1, h - 1]).T
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = (x - x0).astype(np.float32)[:, None], (y - y0).astype(np.float32)[:, None]
    top = (1 - dx) * field[:, y0, x0] + dx * field[:, y0, x1]
    bottom = (1 - dx) * field[:, y1, x0] + dx * field[:, y1, x1]
    return (1 - dy) * top + dy * bottom


def pixel_controls(points, scores, xy):
    """Controls of the pixels at integer xy (snapped queries): [controls,N,3] and [controls,N].

    Reads each pixel directly instead of bilinear weights of zero, so a non-finite neighbour
    cannot leak into a query (0 * nan is nan).
    """
    x, y = np.rint(xy).astype(np.int64).T
    return points[:, y, x], scores[:, y, x]


def all_pixel_controls(points, scores, xy):
    """Controls of queries on every pixel centre of the field: [controls,H*W,3] and [controls,H*W].

    rgb_box_all queries all pixels in row-major order (y outer, x inner, as dense_queries with step
    1 gives them), which is the order of reshape(H * W), so the fields are reshaped instead of
    gathered with 1.2 M indices. The order is checked first, so other queries fail instead of
    reading another pixel's controls.
    """
    n_ctrl, h, w, channels = points.shape
    if not (len(xy) == h * w and np.array_equal(xy[:, 0], np.tile(np.arange(w), h))
            and np.array_equal(xy[:, 1], np.repeat(np.arange(h), w))):
        raise ValueError(f"all-pixel queries must be the {w}x{h} pixel centres in row-major order")
    return points.reshape(n_ctrl, h * w, channels), scores.reshape(n_ctrl, h * w)


# Queries per call of the official evaluate_bspline_conf, which multiplies the basis and the controls
# as a [frames, controls, 3, points] float32 tensor before summing: 16-18 GB for every pixel of a box
# in one call, about 2 GB per chunk. The other modes have at most 73,216 queries per query frame, so
# they still make the single call they made before.
SPLINE_POINT_CHUNK = 2 ** 17


def evaluate_tracks(points, scores, times, xyz, conf, ids):
    """Evaluate the curves of queries `ids` at `times` into xyz[:, ids] and conf[:, ids].

    points [controls,N,3] and scores [controls,N] are the queries' controls. Returns the number of
    evaluator calls (chunks of SPLINE_POINT_CHUNK queries).
    """
    import torch
    from trace_anything.trace_anything import evaluate_bspline_conf

    calls = 0
    for start in range(0, len(ids), SPLINE_POINT_CHUNK):
        part = slice(start, start + SPLINE_POINT_CHUNK)
        # The official evaluator accepts a spatial grid. Use a 1 x n grid of query pixels.
        path, score = evaluate_bspline_conf(torch.from_numpy(points[:, None, part]),
                                            torch.from_numpy(scores[:, None, part]), times)
        xyz[:, ids[part]] = path[:, 0].numpy()
        conf[:, ids[part]] = score[:, 0].numpy()
        del path, score
        calls += 1
    return calls


def fit_intrinsics(points, confidence):
    """Fit image pixels to normalized camera rays on the confident half of valid pixels."""
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 0) & np.isfinite(confidence)
    if not np.any(valid):
        raise ValueError("First view has no finite positive-depth calibration pixels")
    threshold = np.median(confidence[valid])
    y, x = np.nonzero(valid & (confidence >= threshold))
    xyz = points[y, x].astype(np.float64)
    rays = xyz[:, :2] / xyz[:, 2:]
    K = np.eye(3, dtype=np.float32)
    squared_error = np.zeros(len(x))
    for axis, pixels in enumerate((x, y)):
        design = np.column_stack((rays[:, axis], np.ones(len(x))))
        fit, _, rank, _ = np.linalg.lstsq(design, pixels, rcond=None)
        if rank < 2 or not np.isfinite(fit).all() or fit[0] <= 0:
            raise ValueError("First view does not support a positive, finite pinhole fit")
        K[axis, axis], K[axis, 2] = fit
        squared_error += (design @ fit - pixels) ** 2
    return K, dict(pixels=len(x), confidence_threshold=float(threshold),
                   reprojection_rmse_px=float(np.sqrt(squared_error.mean())),
                   fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]))


def project_tracks(xyz, conf, queries, K):
    """Hold positions before each query, then project with the fixed pinhole camera."""
    qframe = queries[:, 0].astype(int)
    active = np.arange(len(xyz))[:, None] >= qframe
    if not active.all():  # every query at frame 0 (rgb_box_all) holds nothing, so skip the full copy
        xyz = np.where(active[..., None], xyz, xyz[qframe, np.arange(len(queries))])
    if not (np.isfinite(xyz).all() and np.isfinite(conf).all()) or np.any(xyz[..., 2] == 0):
        raise ValueError("Nonfinite tracks or confidence, or a track on the camera plane")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        uv = xyz[..., :2] / xyz[..., 2:] * K.diagonal()[:2] + K[:2, 2]
    return xyz, uv, active.astype(np.float32)


# rgb_box_all reads every pixel of the box, so one bad sample among 130-150 M must not discard the
# run's GPU work. Earlier box runs had z <= 0 on 0.03-0.3% of their tracks (whole tracks; never a
# non-finite value), which the other modes project mirrored. A larger share means something is wrong.
NON_FINITE_MAX_SHARE = 0.01
NON_FINITE_BORDER_PX = 2  # bad tracks whose query pixel centre is this close to the box edge are counted


def project_tracks_masked(xyz, conf, queries, K):
    """project_tracks for rgb_box_all: returns the bad samples instead of raising at the first one.

    A sample is bad if its 3D point or confidence is non-finite, its z is not positive or its
    projection overflows (z just above 0). Only samples with a finite point and confidence and z > 0
    are projected, with project_tracks' float32 operations in the same order; uv stays NaN at the
    others (inf where the projection overflowed). Returns xyz, uv, vis, the (T, N) bool mask of bad
    samples and their count per cause. K is camera-level and stays strict.
    """
    if not np.isfinite(K).all():
        raise ValueError("Nonfinite intrinsics")
    qframe = queries[:, 0].astype(int)
    active = np.arange(len(xyz))[:, None] >= qframe
    if not active.all():
        xyz = np.where(active[..., None], xyz, xyz[qframe, np.arange(len(queries))])
    with np.errstate(invalid="ignore"):  # NaN compares as False; some numpy builds also flag it
        good = np.isfinite(xyz).all(axis=-1)
        good &= np.isfinite(conf)
        non_finite = good.size - np.count_nonzero(good)
        good &= xyz[..., 2] > 0
    z_not_positive = good.size - np.count_nonzero(good) - non_finite
    uv = np.full(xyz.shape[:-1] + (2,), np.nan, np.float32)
    where = good[..., None]
    with np.errstate(over="ignore"):  # an overflow gives inf, which marks the sample as bad below
        np.divide(xyz[..., :2], xyz[..., 2:], out=uv, where=where)
        np.multiply(uv, K.diagonal()[:2], out=uv, where=where)
        np.add(uv, K[:2, 2], out=uv, where=where)
    good &= np.isfinite(uv).all(axis=-1)
    causes = dict(non_finite=int(non_finite), z_not_positive=int(z_not_positive),
                  projection_overflow=int(good.size - np.count_nonzero(good) - non_finite - z_not_positive))
    return xyz, uv, active.astype(np.float32), ~good, causes


def non_finite_report(bad, queries, size, causes):
    """log["non_finite"] of rgb_box_all from the (T, N) mask of bad samples; size=(W, H) of the box."""
    n_tracks = bad.shape[1]
    samples = int(np.count_nonzero(bad))
    tracks = bad.any(axis=0)
    x, y = queries[:, 1], queries[:, 2]
    # A pixel centre x lies x + 0.5 from the left edge of the box and W - 0.5 - x from the right one.
    border = np.minimum.reduce([x, size[0] - 1 - x, y, size[1] - 1 - y]) + 0.5 <= NON_FINITE_BORDER_PX
    return dict(samples=samples, share=samples / bad.size, tracks_any=int(tracks.sum()),
                tracks_at_query_frame=int(np.count_nonzero(bad[queries[:, 0].astype(int), np.arange(n_tracks)])),
                border_tracks=int(np.count_nonzero(tracks & border)),
                first_frames=np.flatnonzero(bad.any(axis=1))[:5].tolist(), causes=causes,
                max_share=NON_FINITE_MAX_SHARE, border_px=NON_FINITE_BORDER_PX)


DPT_VIEW_CHUNK = 8


def chunk_dpt_heads():
    """Run TraceAnything's DPT heads a few views at a time.

    The heads decode every view independently, but the official code upsamples all views in one
    call. At the box size (40 views of 1408x832) that tensor has more than INT_MAX elements, which
    bilinear upsampling rejects. Decoding the views in chunks gives the same output.
    """
    import torch
    from trace_anything.heads import DPTOutputAdapterFix

    official = DPTOutputAdapterFix.forward
    if getattr(official, "view_chunked", False):
        return

    def forward(self, encoder_tokens, image_size=None):
        n = encoder_tokens[0].shape[0]
        if n <= DPT_VIEW_CHUNK:
            return official(self, encoder_tokens, image_size)
        return torch.cat([official(self, [t[i:i + DPT_VIEW_CHUNK] for t in encoder_tokens], image_size)
                          for i in range(0, n, DPT_VIEW_CHUNK)], dim=0)

    forward.view_chunked = True
    DPTOutputAdapterFix.forward = forward


def preprocess_frames(video, long_side=SETTINGS["long_side"]):
    from PIL import Image
    from scripts.infer import _resize_long_side

    frames = []
    for frame in video:
        img = Image.fromarray(frame)
        if img.height > img.width:
            img = img.transpose(Image.Transpose.ROTATE_90)
        img = _resize_long_side(img, long_side)
        w, h = img.size
        patch = SETTINGS["patch_size"]
        frames.append(np.asarray(img.crop((0, 0, w - w % patch, h - h % patch))))
    return np.stack(frames)


def value_range(values):
    """min, median and max of the finite values (None when there are none), for log fields."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(min=None, median=None, max=None)
    return dict(min=round(float(values.min()), 4), median=round(float(np.median(values)), 4),
                max=round(float(values.max()), 4))


def host_peak_rss_gb():
    """Peak resident host memory of this process since it started, in GiB (ru_maxrss is KiB on Linux).

    One invocation runs every clip and mode in the same process, so this is the maximum so far.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak * (1 if sys.platform == "darwin" else 1024) / GIB, 2)


def run_one(model, frames, queries, max_views, live, snapped=False, all_pixels=False):
    """Track `queries` ([t, x, y] in pixels of the model frames) with at most max_views views.

    With `snapped` the queries sit on pixel centres and each reads its own pixel's controls; with
    `all_pixels` they are every pixel centre in row-major order and read the reshaped fields
    (all_pixel_controls), and bad samples are marked (project_tracks_masked) up to
    NON_FINITE_MAX_SHARE instead of stopping the run; otherwise the controls are sampled bilinearly.
    """
    import torch
    from torchvision import transforms
    from trace_anything.trace_anything import evaluate_bspline_conf

    T, H, W, _ = frames.shape
    qframe = queries[:, 0].astype(int)
    selected = select_views(T, np.unique(qframe), max_views)
    times = torch.from_numpy(np.arange(T, dtype=np.float32) / max(1, T - 1))
    normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    views = [dict(img=normalize(frames[k]).unsqueeze(0).cuda(), time_step=float(times[k])) for k in selected]

    xyz = np.empty((T, len(queries), 3), np.float32)
    conf = np.empty((T, len(queries)), np.float32)
    depths = np.empty((len(selected), H, W), np.float32)
    query_controls = {}
    with torch.no_grad():
        with live.stage("forward", views=len(selected), width=W, height=H, dpt_view_chunk=DPT_VIEW_CHUNK):
            # Release the dense all-pairs predictions and local head before evaluating our timeline.
            controls = [(p["ctrl_pts3d"], p["ctrl_conf"]) for p in model.forward(views)]
            torch.cuda.synchronize()
            del views
        with live.stage("view_depths", views=len(selected)) as entry:
            for i, k in enumerate(selected):
                pts, scores = (tensor.float().cpu() for tensor in controls[i])
                point_map, score_map = evaluate_bspline_conf(pts, scores, times[k:k + 1])
                point_map = point_map[0].numpy()
                if i == 0:
                    K, fit = fit_intrinsics(point_map, score_map[0].numpy())
                    entry["intrinsics_fit"] = fit
                z = point_map[..., 2]
                depths[i] = np.where(np.isfinite(point_map).all(axis=-1) & (z > 0), z, 0)
                if (qframe == k).any():
                    query_controls[int(k)] = (pts.numpy(), scores.numpy())
        del controls
        for k, (pts, scores) in query_controls.items():
            mask = qframe == k
            with live.stage("sample_query_frame", frame=k, queries=int(mask.sum()), snapped=snapped,
                            all_pixels=all_pixels, spline_chunk=SPLINE_POINT_CHUNK) as entry:
                xy = queries[mask, 1:]
                if all_pixels:
                    sampled, sampled_conf = all_pixel_controls(pts, scores, xy)
                elif snapped:
                    sampled, sampled_conf = pixel_controls(pts, scores, xy)
                else:
                    sampled = bilinear_controls(pts, xy)
                    sampled_conf = bilinear_controls(scores[..., None], xy)[..., 0]
                entry["spline_calls"] = evaluate_tracks(sampled, sampled_conf, times, xyz, conf, np.flatnonzero(mask))
                z = xyz[k, mask, 2]
                entry.update(query_frame_depth=value_range(z), invalid=int((~np.isfinite(z) | (z <= 0)).sum()))
    with live.stage("projection", queries=len(queries), frames=T) as entry:
        if not all_pixels:
            xyz, uv, vis = project_tracks(xyz, conf, queries, K)
        else:
            xyz, uv, vis, bad, causes = project_tracks_masked(xyz, conf, queries, K)
            report = live.runlog.log["non_finite"] = non_finite_report(bad, queries, (W, H), causes)
            entry["non_finite_samples"] = report["samples"]
            message = (f"{report['samples']} of {bad.size} samples ({report['share']:.4%}) bad ("
                       + ", ".join(f"{name} {n}" for name, n in causes.items())
                       + f") in {report['tracks_any']} tracks: {report['tracks_at_query_frame']} bad at the query "
                       f"frame, {report['border_tracks']} with a query within {NON_FINITE_BORDER_PX} px of the box "
                       f"edge, first frames {report['first_frames']}")
            if report["share"] > NON_FINITE_MAX_SHARE:
                live.event("non_finite", f"{message}; above {NON_FINITE_MAX_SHARE:.0%}, run stopped")
                raise ValueError(f"Too many bad track samples: {message}")
            if report["samples"]:
                live.warn(f"{message}; set to NaN with vis and conf 0", kind="non_finite")
                # Every saved coordinate array derives from xyz and uv (save_outputs).
                xyz[bad], uv[bad] = np.nan, np.nan
                vis[bad], conf[bad] = 0, 0
            else:
                live.event("non_finite", f"no bad track samples among {bad.size}")
            del bad
    return dict(queries=queries, xyz=xyz, uv=uv, vis=vis, conf=conf, selected=selected,
                depths=depths, K=K, fit=fit)


def write_overlay(frames, tracks2d, vis, queries, path, fps, trail=8):
    import cv2

    _, h, w, _ = frames.shape
    x = queries[:, 1]
    hue = (x - x.min()) / (np.ptp(x) + 1e-6) * 170
    hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], axis=1).astype(np.uint8)
    colors = cv2.cvtColor(hsv[None], cv2.COLOR_HSV2RGB)[0].tolist()
    qframe = queries[:, 0].astype(int)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "23", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t, frame in enumerate(frames):
            img = frame.copy()
            for n in np.flatnonzero(vis[t] > 0.5):
                start = max(qframe[n], t - trail)
                line = tracks2d[start:t + 1, n]
                # rgb_box_all keeps bad samples as NaN with vis 0: leave them out of the trail, never cast them
                line = np.rint(line[np.isfinite(line).all(axis=1)]).clip(-2**30, 2**30).astype(np.int32)
                if len(line) > 1:
                    cv2.polylines(img, [line], False, colors[n], 1, cv2.LINE_AA)
                cv2.circle(img, tuple(map(int, line[-1])), 2, colors[n], -1, cv2.LINE_AA)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg exited with code {proc.returncode}")


def save_outputs(d, frames, r, out_dir, mode, overlay, live):
    """Write tracks.npz, result.npz and overlay.mp4 to out_dir; return the saved tracks' statistics.

    The model works in pixels of `frames`; tracks.npz keeps them as tracks2d (or, for box runs,
    moves everything to full-frame pixels), while result.npz and overlay.mp4 stay at the model size
    so that their intrinsics match their own depth and video.
    """
    from PIL import Image
    from run_log import track_statistics
    from track3d_data import nearest_resize, scale_intrinsics

    from track3d_data import compact_tracks, crop_to_full_frame, overlay_subset

    T, H, W, _ = frames.shape
    size = (W, H)
    dense = MODES[mode].get("dense", False)
    eye = np.repeat(np.eye(4, dtype=np.float32)[None], T, axis=0)
    if MODES[mode].get("all_pixels") and size == tuple(d["orig_size"]):
        # The model saw the recorded box unchanged, so its pixels are the recorded ones; this skips
        # to_size's float64 copies of 1.2 M tracks x T frames.
        uv_orig = r["uv"]
    else:
        with np.errstate(over="raise", invalid="raise"):
            uv_orig = to_size(r["uv"], size, d["orig_size"]).astype(np.float32)
    tracks = dict(
        queries=r["queries"], tracks2d=r["uv"], tracks2d_orig=uv_orig,
        track_depth=r["xyz"][..., 2], tracks3d_cam=r["xyz"], tracks3d_world=r["xyz"],
        vis=r["vis"], conf=r["conf"], c2w=eye, intrinsics=np.repeat(r["K"][None], T, axis=0),
        frame_idx=d["frame_idx"], timestamps=d["timestamps"], fps=np.float32(d["fps"]),
        size=size, orig_size=d["orig_size"], mode=mode, settings=json.dumps(mode_settings(mode)))
    if "box" in d:
        # Model pixels so far (the box itself for rgb_box_all, where this is a pure shift); the
        # queries, the 2D tracks and the intrinsics go to recorded box pixels, then to the full frame.
        tracks = crop_to_full_frame(tracks, d["box"], d["full_size"], model_size=size)
    saved = compact_tracks(tracks) if dense else tracks
    with live.stage("write_tracks", tracks=len(r["queries"]), frames=T) as entry:
        np.savez_compressed(out_dir / "tracks.npz", **saved)
        entry.update(bytes=os.path.getsize(out_dir / "tracks.npz"), host_peak_rss_gb=host_peak_rss_gb())

    with live.stage("track_stats") as entry:
        if "box" in d:
            stats_queries, stats_size = saved["queries"], d["full_size"]
        else:  # tracks.npz keeps the queries in model pixels; tracks2d_orig is in recorded pixels
            stats_queries = np.array(saved["queries"], np.float32, copy=True)
            stats_queries[:, 1:] = to_size(stats_queries[:, 1:], size, d["orig_size"])
            stats_size = d["orig_size"]
        stats = track_statistics(stats_queries, saved["tracks2d_orig"], saved["vis"], stats_size,
                                 tracks3d=saved["tracks3d_cam"])
        entry["host_peak_rss_gb"] = host_peak_rss_gb()
    del tracks, saved

    with live.stage("write_result") as entry:
        scale = min(1, 336 / max(W, H))
        w, h = int(W * scale), int(H * scale)
        nearest = np.abs(np.arange(T)[:, None] - r["selected"]).argmin(axis=1)
        depths = nearest_resize(r["depths"], w, h)[nearest]
        K = scale_intrinsics(r["K"], size, (w, h))
        colors = np.empty((T, 3, h, w), np.float16)
        for t, frame in enumerate(frames):
            rgb = Image.fromarray(frame).resize((w, h), Image.Resampling.BILINEAR)
            colors[t] = np.asarray(rgb).transpose(2, 0, 1).astype(np.float32) / 255
        # Dense runs keep their tracks in tracks.npz only, so result.npz stays small.
        track_arrays = {} if dense else dict(coords=r["xyz"], visibs=r["vis"][..., None])
        np.savez_compressed(out_dir / "result.npz", depths=depths, video=colors, extrinsics=eye,
                            intrinsics=np.repeat(K[None], T, axis=0), **track_arrays)
        entry.update(width=w, height=h, bytes=os.path.getsize(out_dir / "result.npz"),
                     host_peak_rss_gb=host_peak_rss_gb())
    if overlay:
        ids = overlay_subset(len(r["queries"]))  # every track of a sparse run
        with live.stage("write_overlay", tracks=len(ids), width=W, height=H) as entry:
            write_overlay(frames, r["uv"][:, ids], r["vis"][:, ids], r["queries"][ids], out_dir / "overlay.mp4",
                          d["fps"])
            entry.update(bytes=os.path.getsize(out_dir / "overlay.mp4"), host_peak_rss_gb=host_peak_rss_gb())
    return stats


def json_default(value):
    """numpy scalars and arrays in a log dict, written as plain JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False, default=json_default)
        f.write("\n")
    os.replace(f.name, path)


def merge_summary(path, rows):
    """Write summary.json: the existing rows with this invocation's rows replacing or added by (clip, mode)."""
    merged = {}
    if path.is_file():
        with path.open() as f:
            merged = {(row["clip"], row["mode"]): row for row in json.load(f)}
    merged.update({(row["clip"], row["mode"]): row for row in rows})
    write_json(path, list(merged.values()))


class LiveLog:
    """A RunLog (common/run_log.py) whose log.json is rewritten after every stage and event.

    The writes are atomic (write_json), so a run killed mid-way still leaves a readable log with
    status "running" and every stage it finished.
    """

    def __init__(self, runlog, path):
        self.runlog, self.path = runlog, path

    @contextlib.contextmanager
    def stage(self, name, **fields):
        with self.runlog.stage(name, **fields) as entry:
            yield entry
        self.save()

    def event(self, kind, message="", **fields):
        entry = self.runlog.event(kind, message, **fields)
        self.save()
        return entry

    def warn(self, message, kind="warning", **fields):
        """Add `message` to log["warnings"] (read by the summaries) and record it as an event."""
        self.runlog.log.setdefault("warnings", []).append(message)
        return self.event(kind, message, **fields)

    def save(self):
        write_json(self.path, self.runlog.log)


class PeakMemory:
    """Run-level peak of torch.cuda.max_memory_allocated across per-attempt windows.

    The CUDA peak counters are reset when a view attempt starts, so each attempt logs its own
    peak (and RunLog's torch_peak_so_far_gb counts from that reset); peak_gb stays the maximum
    since the run started, model loading included.
    """

    def __init__(self):
        import torch

        self.cuda = torch.cuda
        self.cuda.reset_peak_memory_stats()
        self.run = 0

    def window(self):
        """(allocated, reserved) peak GiB since the last window started; then start a new window."""
        allocated, reserved = self.cuda.max_memory_allocated(), self.cuda.max_memory_reserved()
        self.run = max(self.run, allocated)
        self.cuda.reset_peak_memory_stats()
        return round(allocated / GIB, 2), round(reserved / GIB, 2)

    def run_gb(self):
        return round(max(self.run, self.cuda.max_memory_allocated()) / GIB, 2)


def print_summary(rows):
    print(f"\n{'clip':11s} {'mode':17s} {'status':7s} {'frames':>6s} {'views':>5s} {'fps':>5s} "
          f"{'infer_s':>8s} {'peak_gb':>7s}  note")
    for r in rows:
        print(f"{r['clip']:11s} {r['mode']:17s} {r['status']:7s} {r.get('frames', ''):>6} "
              f"{r.get('views', ''):>5} {r.get('fps', ''):>5} {r.get('infer_s', ''):>8} "
              f"{r.get('peak_gb', ''):>7}  {r.get('error', '')[:80]}")


def main():
    args = parse_args()
    sys.path[:0] = [str(args.common_dir.resolve()), str(args.repo_dir.resolve())]
    from run_log import RunLog
    from track3d_data import BOXES, box_model_size, has_crop, scale_intrinsics

    code_paths = [Path(__file__).resolve(), args.common_dir / "track3d_data.py", args.common_dir / "run_log.py"]
    summary_path = args.out_dir / "summary.json"
    jobs = [(clip, mode) for clip in args.clips for mode in args.modes
            if not MODES[mode].get("box") or has_crop(args.data_dir / clip)]
    for clip in args.clips:
        for mode in args.modes:
            if (clip, mode) not in jobs:
                print(f"{clip}/{mode}: no box crop for this clip (common/export_crops.py), skipped")
    model, rows = None, []
    for i, (clip, mode) in enumerate(jobs, 1):
        tag = f"[{i}/{len(jobs)}] {clip}/{mode}"
        out_dir = args.out_dir / clip / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "log.json"
        files = ["tracks.npz", "result.npz"] + ([] if args.no_overlay else ["overlay.mp4"])
        if log_path.is_file() and all((out_dir / name).is_file() for name in files):
            with log_path.open() as f:
                old = json.load(f)
            if old.get("status") == "ok":
                print(f"{tag}: already done, skipped")
                rows.append(old)
                merge_summary(summary_path, rows)
                continue

        settings = mode_settings(mode)
        log = dict(clip=clip, mode=mode, status="running", metric=False, settings=settings,
                   checkpoint=str(args.ckpt), overlay=not args.no_overlay)
        started = time.perf_counter()
        runlog = peaks = None
        try:
            import torch
            from scripts.infer import _build_model_from_cfg, _load_cfg
            from track3d_data import dense_queries, load_clip

            runlog = RunLog(log, code_paths)
            live = LiveLog(runlog, log_path)
            live.save()
            log["gpu"] = torch.cuda.get_device_name(0)
            peaks = PeakMemory()
            if model is None:
                with live.stage("model_load", config=SETTINGS["model_config"], checkpoint=str(args.ckpt)):
                    cfg = _load_cfg(str(args.repo_dir / SETTINGS["model_config"]))
                    model = _build_model_from_cfg(cfg, str(args.ckpt), torch.device("cuda"))
                    chunk_dpt_heads()

            clip_dir = args.data_dir / clip
            box = bool(settings.get("box"))
            all_pixels = bool(settings.get("all_pixels"))
            model_size = None
            if settings.get("multiple"):  # the box resized for the model
                x0, y0, x1, y1 = BOXES[clip]
                model_size = box_model_size((x1 - x0, y1 - y0), settings["long_side"], settings["multiple"])
            with live.stage("load_clip", fps=settings["target_fps"], max_frames=settings["max_frames"], crop=box,
                            size=list(model_size) if model_size else None) as entry:
                d = load_clip(clip_dir, fps=settings["target_fps"], max_frames=settings["max_frames"],
                              size=model_size if box else SETTINGS["input_size"], depth_size="native", crop=box)
                entry.update(frames=len(d["frame_idx"]), loaded_size=list(d["size"]))
                if box:
                    entry.update(box=list(d["box"]), box_size=list(d["box_size"]))
            if box:
                log["box"] = list(d["box"])
            if model_size is not None:
                if tuple(d["box"]) != tuple(BOXES[clip]):
                    raise ValueError(f"crop.npz box {d['box']} differs from BOXES[{clip!r}] {BOXES[clip]}")
                # The frames are the resized box; the model receives them unchanged.
                frames = d.pop("video")
                W, H = frames.shape[2], frames.shape[1]
                if (W, H) != tuple(model_size) or W % settings["multiple"] or H % settings["multiple"] or W < H:
                    raise ValueError(f"model input {W}x{H} must be {model_size[0]}x{model_size[1]} with W >= H "
                                     f"and multiples of {settings['multiple']}")
            else:
                if box:  # the box's longer side, so the box keeps the recorded resolution
                    settings["long_side"] = max(d["size"])
                with live.stage("preprocess", long_side=settings["long_side"]) as entry:
                    video = d.pop("video")
                    frames = preprocess_frames(video, settings["long_side"])
                    entry.update(width=frames.shape[2], height=frames.shape[1])
                    if all_pixels:  # every query is a recorded box pixel, so the model must get those pixels
                        entry["unchanged"] = frames.shape == video.shape and np.array_equal(frames, video)
                        if not entry["unchanged"]:
                            raise ValueError(f"rgb_box_all needs the recorded {video.shape[2]}x{video.shape[1]} box "
                                             f"unchanged, preprocessing gave {frames.shape[2]}x{frames.shape[1]}")
                    del video
            T, H, W, _ = frames.shape
            recorded = tuple(int(v) for v in d["orig_size"])  # recorded pixels: the box or the full frame
            aspect_change = ((W / H) / (recorded[0] / recorded[1]) - 1) * 100
            live.event("model_input", f"model input {W}x{H} from {recorded[0]}x{recorded[1]} recorded pixels",
                       aspect_change_percent=round(aspect_change, 3), scale_x=round(W / recorded[0], 6),
                       scale_y=round(H / recorded[1], 6))

            snapped = bool(settings.get("snap_queries"))
            with live.stage("queries", snapped=snapped) as entry:
                if snapped:
                    queries, snap = box_queries(clip_dir, d, (W, H), settings["query_step"])
                    entry.update(snap)
                elif all_pixels:  # the model frames are the recorded box (checked above)
                    queries = dense_queries(T, (W, H), settings["query_step"], frames=settings["query_frames"])
                else:
                    queries = make_queries(T, (W, H))
            qframes, counts = np.unique(queries[:, 0].astype(int), return_counts=True)
            live.event("queries", f"{len(queries)} queries at frames {qframes.tolist()}",
                       per_query_frame={str(t): int(n) for t, n in zip(qframes, counts)})
            if snapped:
                live.event("query_snap", f"snapped to model pixel centres: median {snap['snap_recorded_px_median']} "
                           f"and max {snap['snap_recorded_px_max']} recorded px, {snap['duplicates']} duplicates",
                           **snap)
            log["model_input"] = dict(
                width=W, height=H, multiple=settings.get("multiple", SETTINGS["patch_size"]),
                aspect_change_percent=round(aspect_change, 3), scale_x=round(W / recorded[0], 6),
                scale_y=round(H / recorded[1], 6), box=list(d["box"]) if box else None,
                box_size=list(d["box_size"]) if box else None, frames=T, fps=round(float(d["fps"]), 3),
                query_frames=qframes.tolist(), query_frame_numbers=d["frame_idx"][qframes].tolist(),
                query_step=settings.get("query_step"), query_subsample=settings.get("query_subsample"),
                queries=len(queries), snapped=snapped, snap=snap if snapped else None)
            if all_pixels:
                log["model_input"]["all_pixels"] = True
            live.save()

            view_counts = [settings["max_views"], *settings.get("fallback_views", [])]
            attempts = log["view_attempts"] = []
            for n, views in enumerate(view_counts):
                torch.cuda.empty_cache()
                peaks.window()
                attempt = dict(views=views, status="running")
                attempts.append(attempt)
                begin = time.perf_counter()
                try:
                    with live.stage("view_attempt", attempt=n + 1, views=views) as entry:
                        r = run_one(model, frames, queries, views, live, snapped, all_pixels)
                        entry["host_peak_rss_gb"] = host_peak_rss_gb()
                    attempt["status"] = "ok"
                except torch.cuda.OutOfMemoryError as exc:
                    attempt.update(status="out_of_memory", error=str(exc)[:500])
                    if n + 1 == len(view_counts):
                        raise
                except Exception as exc:
                    attempt.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:500]}")
                    raise
                finally:
                    attempt["seconds"] = round(time.perf_counter() - begin, 2)
                    attempt["peak_gb"], attempt["reserved_peak_gb"] = peaks.window()
                if attempt["status"] == "ok":
                    break
                live.warn(f"out of GPU memory with {views} views", kind="oom_fallback", next_views=view_counts[n + 1],
                          seconds=attempt["seconds"], peak_gb=attempt["peak_gb"], error=attempt["error"])

            K_recorded = scale_intrinsics(d["intrinsics"][0], tuple(d["size"]), (W, H))
            fit = dict(r["fit"], recorded=dict(fx=float(K_recorded[0, 0]), fy=float(K_recorded[1, 1]),
                                               cx=float(K_recorded[0, 2]), cy=float(K_recorded[1, 2])))
            live.event("intrinsics_fit", f"view 0: fx {fit['fx']:.1f} fy {fit['fy']:.1f} cx {fit['cx']:.1f} "
                       f"cy {fit['cy']:.1f}, RMSE {fit['reprojection_rmse_px']:.2f} px (recorded camera fx "
                       f"{fit['recorded']['fx']:.1f} fy {fit['recorded']['fy']:.1f})", **fit)
            if fit["reprojection_rmse_px"] > FIT_RMSE_WARN_PX:
                live.warn(f"intrinsics fit RMSE {fit['reprojection_rmse_px']:.1f} px above {FIT_RMSE_WARN_PX} px: "
                          "the 2D tracks are projected with a poor camera")
            log.update(frames=T, fps=round(d["fps"], 2), queries=len(r["queries"]),
                       views=len(r["selected"]), selected_clip_indices=r["selected"].tolist(),
                       selected_frame_idx=d["frame_idx"][r["selected"]].tolist(), size=[W, H],
                       intrinsics_used=r["K"].tolist(), intrinsics_fit=fit, infer_s=attempts[-1]["seconds"],
                       peak_gb=peaks.run_gb(), host_peak_rss_gb=dict(after_tracking=host_peak_rss_gb()))
            live.save()
            with TemporaryDirectory(dir=out_dir) as staging:
                stage = Path(staging)
                log["track_stats"] = save_outputs(d, frames, r, stage, mode, not args.no_overlay, live)
                for name in files:
                    os.replace(stage / name, out_dir / name)
            log["host_peak_rss_gb"]["after_saving"] = host_peak_rss_gb()
            log["status"] = "ok"
            del d, frames, r
        except Exception as exc:
            log.update(status="error", error=repr(exc), traceback=traceback.format_exc())
            if peaks is not None:
                log.setdefault("peak_gb", peaks.run_gb())
        if runlog is not None:
            runlog.finish(out_dir)
        if peaks is not None:  # the per-attempt resets make finish()'s value count from the last reset only
            log["peak_note"] = PEAK_NOTE
            try:
                if "torch_peak_so_far_gb" in log:
                    log["torch_peak_so_far_gb"] = peaks.run_gb()
            except Exception as exc:
                log.setdefault("warnings", []).append(f"run peak memory unavailable: {exc!r}")
        log["total_s"] = round(time.perf_counter() - started, 2)
        write_json(log_path, log)
        rows.append(log)
        merge_summary(summary_path, rows)
        print(f"{tag}: {log['status']} ({log['total_s']} s) {log.get('error', '')}")

    print_summary(rows)
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"\nDone: {n_ok} of {len(jobs)} runs ok. Results: {args.out_dir}")
    return int(n_ok != len(jobs))


if __name__ == "__main__":
    sys.exit(main())

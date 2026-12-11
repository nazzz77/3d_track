"""Load preprocessed track3d clips (preprocessed_data/<clip>/clip.npz) for any tracking method.

Every method should load its frames through load_clip(), so that all methods see the same
frames, the same LiDAR depth and the same camera intrinsics. Only numpy and Pillow are needed.

Example (SpatialTrackerV2 inputs):
    clip = load_clip("preprocessed_data/pen", fps=10, max_frames=200, size=(518, 392))
    clip["video"]       # (T, 392, 518, 3) uint8
    clip["depth"]       # (T, 392, 518) float32 meters, 0 where invalid
    clip["intrinsics"]  # (T, 3, 3) in pixels of the 518x392 frames
"""
import io
import json
import math
import os
import re

import numpy as np
from PIL import Image


def read_meta(clip_dir):
    with open(os.path.join(clip_dir, "meta.json")) as f:
        return json.load(f)


def nearest_resize(a, width, height):
    """Nearest-neighbour resize of an (H, W) or (T, H, W) array using pixel centers."""
    h, w = a.shape[-2:]
    ys = np.minimum(((np.arange(height) + 0.5) * h / height).astype(int), h - 1)
    xs = np.minimum(((np.arange(width) + 0.5) * w / width).astype(int), w - 1)
    return a[..., ys, :][..., xs]


def scale_intrinsics(K, src_size, dst_size):
    """Rescale (..., 3, 3) intrinsics from src_size=(W, H) to dst_size=(W, H) (pixel-center convention)."""
    sx = dst_size[0] / src_size[0]
    sy = dst_size[1] / src_size[1]
    K = np.array(K, dtype=np.float32, copy=True)
    K[..., 0, 0] *= sx
    K[..., 1, 1] *= sy
    K[..., 0, 2] = (K[..., 0, 2] + 0.5) * sx - 0.5
    K[..., 1, 2] = (K[..., 1, 2] + 0.5) * sy - 0.5
    return K


# Dense grid default: a query every DENSE_STEP pixels at the same query frames as the sparse
# grids (frame 0, 1/3 and 2/3 of the clip).
DENSE_STEP = 4
QUERY_FRACS = (1 / 3, 2 / 3)
# Large per-track arrays of dense runs are stored at half precision. The 2D tracks stay float32
# because float16 steps are a full pixel above 1024.
HALF_PRECISION_KEYS = ("track_depth", "tracks3d_cam", "tracks3d_world", "vis", "conf")
# Bounding-box crops: boxes (x0, y0, x1, y1 in 1920x1440 pixels) around the small objects,
# cut at the recorded resolution by common/export_crops.py. Each covers the object's whole range
# of motion with some margin; sizes are multiples of 64. The pen box was measured from the pen's
# dark pixels in every frame; the shoelace box was drawn by hand from frames across the clip.
BOXES = {
    "pen": (384, 256, 1792, 1088),       # 1408x832, the pen in the bowl, lifted and on the table
    "shoelace": (256, 416, 1344, 1440),  # 1088x1024, the shoe and the laces at their widest
}
# Resized box modes. rgb_box<L>_dense resizes the box so that its long side is L pixels
# (e.g. rgb_box704_dense), which keeps the model input near its training resolution while the
# object still covers more pixels than in a full-frame run. The queries are every DENSE_STEP
# recorded pixels at the reference query frames.
# A _fps<N> suffix (e.g. rgb_box704_dense_fps30) changes the frame rate from REF_FPS.
BOX_MODE = re.compile(r"rgb_box(\d+)_dense(?:_fps(\d+))?$")
# Every run samples the stored 30 fps frames at REF_FPS, capped at REF_MAX_FRAMES; the query frames
# of all runs of a clip are the original frame numbers that this reference selection gives.
REF_FPS, REF_MAX_FRAMES = 10, 200


def box_mode(mode):
    """Settings of a resized box mode name as dict(long_side, fps), or None for any other mode.

    fps is REF_FPS unless the name says otherwise.
    """
    m = BOX_MODE.match(mode)
    if not m:
        return None
    return dict(long_side=int(m.group(1)), fps=int(m.group(2)) if m.group(2) else REF_FPS)


def box_model_size(box_size, long_side=None, multiple=1):
    """(width, height) a box of box_size=(W, H) is resized to for a model input.

    The long side becomes `long_side` and the short side keeps the aspect ratio; both are then
    rounded to the nearest multiple of `multiple` (halves round up; at least one multiple), so the
    aspect ratio can change: by about 1% for multiples of 16, by up to about 8% for multiples of 64.
    long_side=None keeps the box size, which must already fit `multiple`.
    """
    width, height = int(box_size[0]), int(box_size[1])
    if long_side is None:
        if width % multiple or height % multiple:
            raise ValueError(f"box {width}x{height} is not a multiple of {multiple}")
        return width, height
    scale = long_side / max(width, height)
    return tuple(max(multiple, int(math.floor(v * scale / multiple + 0.5)) * multiple) for v in (width, height))


def resize_points(xy, src_size, dst_size):
    """Move (..., 2) pixel coordinates from src_size=(W, H) frames to dst_size frames.

    Integer coordinates are pixel centers, as in scale_intrinsics and in PIL's resize, so a point
    keeps its place in the picture: x' = (x + 0.5) * W' / W - 0.5.
    """
    scale = np.array([dst_size[0] / src_size[0], dst_size[1] / src_size[1]], np.float64)
    return ((np.asarray(xy, np.float64) + 0.5) * scale - 0.5).astype(np.float32)


def query_frames(T, fracs=QUERY_FRACS):
    """Frame 0 plus the frame at each fraction of a T-frame clip, as used by every query grid."""
    frames = [0]
    for frac in fracs:
        t = int(round(frac * (T - 1)))
        if 0 < t < T:
            frames.append(t)
    return frames


def dense_queries(T, size, step=DENSE_STEP, frames=None):
    """Queries [t, x, y] every `step` pixels of `size` frames, at each of query_frames(T).

    Points sit on pixel centers at x, y = step // 2, step // 2 + step, ... (2, 6, 10, ... for
    step 4), so the 1408x832 pen box gives 352 x 208 = 73,216 points per query frame. Rows of one
    query frame follow each other, so a query frame's grid is queries[k * n:(k + 1) * n].
    `frames` replaces query_frames(T), e.g. with reference_query_frames() for another frame rate.
    """
    width, height = size
    gx, gy = np.meshgrid(np.arange(step // 2, width, step), np.arange(step // 2, height, step))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    frames = query_frames(T) if frames is None else [int(t) for t in frames]
    return np.concatenate([np.column_stack([np.full(len(grid), t), grid]) for t in frames]).astype(np.float32)


def reference_query_frames(clip_dir, frame_idx):
    """Indices into `frame_idx` of the query frames that the REF_FPS runs of this clip use.

    The reference is the stored clip sampled at REF_FPS (at most REF_MAX_FRAMES frames) and
    query_frames() of that selection. For a clip loaded that way this returns query_frames(T);
    for another frame rate it returns where the same original frame numbers sit, so every run
    of a clip starts its tracks at the same pictures. Raises if a frame is not in `frame_idx`.
    """
    meta = read_meta(clip_dir)
    with np.load(os.path.join(clip_dir, "clip.npz")) as data:
        stored = data["frame_idx"]
    sel, _ = select_frames(int(meta["n_frames"]), meta["fps"], REF_FPS, REF_MAX_FRAMES)
    numbers = stored[sel][query_frames(len(sel))]
    frame_idx = np.asarray(frame_idx)
    at = np.searchsorted(frame_idx, numbers)
    if (at >= len(frame_idx)).any() or (frame_idx[np.minimum(at, len(frame_idx) - 1)] != numbers).any():
        raise ValueError(f"{clip_dir}: reference query frames {numbers.tolist()} are not all loaded")
    return [int(t) for t in at]


def compact_tracks(arrays):
    """Cast the large per-track arrays of a tracks.npz dict to float16 (for dense runs)."""
    return {k: np.asarray(v, np.float16) if k in HALF_PRECISION_KEYS else v for k, v in arrays.items()}


def has_crop(clip_dir):
    """True if common/export_crops.py wrote a full-resolution box crop for this clip."""
    return os.path.exists(os.path.join(clip_dir, "crop.npz"))


def crop_to_full_frame(arrays, box, full_size, model_size=None):
    """Move a tracks.npz dict from box pixels to the full frame.

    Shifts the queries, the 2D tracks and the principal point by the box corner and sets size
    and orig_size to the full frame, so the viewer treats the run like any other. Cropping keeps
    the camera, so the 3D tracks stay as they are. Call it before compact_tracks.

    model_size=(W, H) is for a box that the model saw resized (load_clip(crop=True, size=...)):
    queries, tracks2d and intrinsics are then in model pixels and are first moved to recorded
    box pixels with resize_points / scale_intrinsics; tracks2d_orig is rebuilt from tracks2d, so
    both end up as the same full-frame coordinates. The file keeps model_size for reference.
    """
    x0, y0 = int(box[0]), int(box[1])
    box_size = (int(box[2]) - x0, int(box[3]) - y0)
    scaled = model_size is not None and tuple(int(v) for v in model_size) != box_size
    out = dict(arrays)
    queries = np.array(out["queries"], np.float32, copy=True)
    K = np.array(out["intrinsics"], np.float32, copy=True)
    if scaled:
        model_size = tuple(int(v) for v in model_size)
        queries[:, 1:] = resize_points(queries[:, 1:], model_size, box_size)
        out["tracks2d"] = resize_points(out["tracks2d"], model_size, box_size)
        out["tracks2d_orig"] = out["tracks2d"]
        K = scale_intrinsics(K, model_size, box_size)
    queries[:, 1] += x0
    queries[:, 2] += y0
    out["queries"] = queries
    for key in ("tracks2d", "tracks2d_orig"):
        if key in out:
            xy = np.array(out[key], np.float32, copy=True)
            xy[..., 0] += x0
            xy[..., 1] += y0
            out[key] = xy
    K[..., 0, 2] += x0
    K[..., 1, 2] += y0
    out.update(intrinsics=K, size=np.array(full_size), orig_size=np.array(full_size), box=np.array(box))
    if scaled:
        out["model_size"] = np.array(model_size)
    return out


def overlay_subset(n, limit=2000):
    """Sorted indices of at most `limit` of n tracks, a fixed random sample for overlay videos."""
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(0).choice(n, limit, replace=False))


def select_frames(n, src_fps, fps=None, max_frames=None):
    """Indices into the stored frames for a target fps, capped at max_frames."""
    stride = 1 if fps is None else max(1, round(src_fps / fps))
    if max_frames is not None and math.ceil(n / stride) > max_frames:
        stride = math.ceil(n / max_frames)
    return np.arange(0, n, stride), stride


def load_frames(clip_dir, frame_idx, size=None):
    """Decode original Stray frame numbers in request order as (T, H, W, 3) uint8.

    size is (width, height). By default, keep the stored JPEG dimensions.
    """
    path = os.path.join(clip_dir, "clip.npz")
    requested = np.asarray(frame_idx)
    if requested.ndim != 1 or (requested.size and requested.dtype.kind not in "iu"):
        raise ValueError("frame_idx must be a one-dimensional sequence of integer frame numbers")
    with np.load(path) as data:
        stored = data["frame_idx"]
        indices = np.searchsorted(stored, requested)
        found = indices < len(stored)
        found[found] = stored[indices[found]] == requested[found]
        if not found.all():
            missing = np.unique(requested[~found]).tolist()
            raise ValueError(f"{path}: missing original Stray frame numbers {missing}")
        width, height = map(int, data["frame_size"] if size is None else size)
        frames = np.empty((len(indices), height, width, 3), dtype=np.uint8)
        if len(indices):
            buf, offsets = data["jpeg_bytes"], data["jpeg_offsets"]
            for t, i in enumerate(indices):
                with Image.open(io.BytesIO(buf[offsets[i]:offsets[i + 1]].tobytes())) as jpeg:
                    image = jpeg.convert("RGB")
                    if image.size != (width, height):
                        image = image.resize((width, height), Image.Resampling.BICUBIC)
                    frames[t] = image
    return frames


def load_clip(clip_dir, fps=None, max_frames=None, size=None, depth_size="frame", crop=False):
    """Load one clip.

    Args:
        clip_dir: preprocessed_data/<clip> folder.
        fps: target frame rate (stored clips are about 30 fps); None keeps every frame.
        max_frames: upper limit on the number of frames; the stride grows to respect it.
        size: (width, height) of the returned frames; None keeps the stored 960x720.
        depth_size: "frame" resizes depth and confidence to `size` (nearest neighbour);
            "native" keeps the LiDAR resolution (256x192).
        crop: read the clip's box crop at the recorded resolution (crop.npz, written by
            common/export_crops.py) instead of the 960x720 frames. With size=None, size and
            orig_size are both the box size and intrinsics are in box pixels, so code that maps
            to orig_size keeps box pixels. With size=(W, H) (see box_model_size) the box frames
            are resized to it (bicubic, like the full frames): size and intrinsics are then the
            model input's and orig_size stays the box size. The dict adds box (x0, y0, x1, y1),
            box_size and full_size (1920, 1440); crop_to_full_frame() moves tracks to the full
            frame. depth_size="frame" samples the LiDAR depth at the centers of the returned pixels.

    Returns a dict with
        video (T, H, W, 3) uint8, depth (T, h, w) float32 meters (0 = invalid),
        conf (T, h, w) uint8 LiDAR confidence 0/1/2, intrinsics (T, 3, 3) for `size`,
        depth_intrinsics (T, 3, 3) for the returned depth resolution,
        c2w (T, 4, 4) identity camera-to-world (the phone was on a fixed tripod),
        arkit_c2w (T, 4, 4) raw ARKit poses (drift a few degrees; for reference only),
        frame_idx (T,) original Stray frame numbers, timestamps (T,) seconds,
        fps (effective frame rate), stride, size (W, H), orig_size (W, H), meta.
    """
    meta = read_meta(clip_dir)
    data = np.load(os.path.join(clip_dir, "clip.npz"))
    n = int(meta["n_frames"])
    sel, stride = select_frames(n, meta["fps"], fps, max_frames)

    frame_size = tuple(int(v) for v in data["frame_size"])
    orig_size = tuple(int(v) for v in data["orig_size"])
    depth_native = tuple(int(v) for v in data["depth_size"])
    box = box_size = None
    if crop:
        cdata = np.load(os.path.join(clip_dir, "crop.npz"))
        if not np.array_equal(cdata["frame_idx"], data["frame_idx"]):
            raise ValueError(f"{clip_dir}: crop.npz and clip.npz hold different frames")
        box = tuple(int(v) for v in cdata["box"])
        box_size = (box[2] - box[0], box[3] - box[1])
        size = box_size if size is None else (int(size[0]), int(size[1]))
        buf, off = cdata["jpeg_bytes"], cdata["jpeg_offsets"]
    else:
        size = frame_size if size is None else (int(size[0]), int(size[1]))
        buf, off = data["jpeg_bytes"], data["jpeg_offsets"]

    frames = []
    for i in sel:
        img = Image.open(io.BytesIO(buf[off[i]:off[i + 1]].tobytes())).convert("RGB")
        if crop and img.size != box_size:
            raise ValueError(f"{clip_dir}: crop frame is {img.size}, expected {box_size}")
        if img.size != size:
            img = img.resize(size, Image.BICUBIC)
        frames.append(np.asarray(img))
    video = np.stack(frames)

    depth = data["depth_mm"][sel].astype(np.float32) / 1000.0
    conf = data["depth_conf"][sel]
    K = data["intrinsics"][sel]
    if depth_size == "frame" and crop:
        # Nearest LiDAR pixel of each returned pixel center (for the unresized box, what
        # nearest_resize to the full frame would give).
        dh, dw = depth.shape[-2:]
        cy = box[1] + (np.arange(size[1]) + 0.5) * box_size[1] / size[1]
        cx = box[0] + (np.arange(size[0]) + 0.5) * box_size[0] / size[0]
        ys = np.minimum((cy * dh / orig_size[1]).astype(int), dh - 1)
        xs = np.minimum((cx * dw / orig_size[0]).astype(int), dw - 1)
        depth, conf = depth[..., ys, :][..., xs], conf[..., ys, :][..., xs]
        d_size = size
    elif depth_size == "frame":
        depth = nearest_resize(depth, *size)
        conf = nearest_resize(conf, *size)
        d_size = size
    elif depth_size == "native":
        d_size = depth_native
    else:
        raise ValueError(f"depth_size must be 'frame' or 'native', got {depth_size!r}")

    if crop:
        intrinsics = np.array(K, np.float32, copy=True)  # the recorded resolution, shifted to the box
        intrinsics[:, 0, 2] -= box[0]
        intrinsics[:, 1, 2] -= box[1]
        if size != box_size:
            intrinsics = scale_intrinsics(intrinsics, box_size, size)
        depth_intrinsics = intrinsics if depth_size == "frame" else scale_intrinsics(K, orig_size, d_size)
    else:
        intrinsics = scale_intrinsics(K, orig_size, size)
        depth_intrinsics = scale_intrinsics(K, orig_size, d_size)
    T = len(sel)
    out = dict(
        video=video,
        depth=depth,
        conf=conf,
        intrinsics=intrinsics,
        depth_intrinsics=depth_intrinsics,
        c2w=np.repeat(np.eye(4, dtype=np.float32)[None], T, 0),
        arkit_c2w=data["arkit_c2w"][sel],
        frame_idx=data["frame_idx"][sel],
        timestamps=data["timestamps"][sel],
        fps=float(meta["fps"]) / stride,
        stride=int(stride),
        size=size,
        orig_size=box_size if crop else orig_size,
        meta=meta,
    )
    if crop:
        out.update(box=box, box_size=box_size, full_size=orig_size)
    return out

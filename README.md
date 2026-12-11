# 3D Point Tracking Baselines

Five 3D point trackers (plus two scene-flow baselines) evaluated on six tabletop manipulation clips recorded with an iPhone (Stray Scanner: RGB, LiDAR depth, intrinsics; fixed tripod), with shared frame selection, shared query definitions, and a local viser viewer.

For all demo GIFs, quantitative comparisons, and analysis across Round 1 (full-frame sparse) and Round 2 (high-resolution bounding-box & all-pixel tracking on `pen` and `shoelace`), see **[RESULTS.md](RESULTS.md)**.

## Methods & Folder Layout

| Method | Modes | Folder |
| --- | --- | --- |
| SpatialTrackerV2 | `rgb`, `rgbd_fixed`, `rgb_static`, `rgbd_demo`, `rgb_box512_dense`, `rgb_box704_dense`, `rgb_box_all` | `spatracker_v2/` |
| DELTA | `rgb`, `rgbd_fixed`, `rgb_box512_dense`, `rgb_box704_dense`, `rgb_box704_dense_fps30`, `rgb_box_all` | `delta/` |
| TrackCraft3R | `rgb`, `rgbd_fixed`, `rgb_box512_dense`, `rgb_box704_dense`, `rgb_box_all` | `trackcraft3r/` |
| Track4World | `rgb`, `rgb_box512_dense`, `rgb_box704_dense`, `rgb_box_all` | `track4world/` |
| TraceAnything | `rgb`, `rgb_box512_dense`, `rgb_box704_dense`, `rgb_box_all` | `traceanything/` |
| MotionCrafter (scene flow) | official `run.py` (512x384, 25-frame windows) | `motioncrafter/` |
| ZeroMSF (scene flow) | official demo on 3 image pairs per clip (+0.1 / +0.3 / +1.0 s) | `zeromsf/` |

Shared utilities live in `common/`:
- `common/preprocess_stray.py` & `common/stray_decode.swift`: decode raw Stray Scanner `.zip` archives into `preprocessed_data/<clip>/clip.npz` (960x720 RGB, 256x192 LiDAR depth & confidence, 1920x1440 intrinsics, timestamps).
- `common/export_crops.py`: cut lossless 1920x1440 bounding-box crops (`BOXES` in `common/track3d_data.py`) into `preprocessed_data/<clip>/crop.npz` (`pen`: 1408x832; `shoelace`: 1088x1024).
- `common/track3d_data.py`: shared data loader (`load_clip`, `load_frames`, `dense_queries`, `crop_to_full_frame`, `compact_tracks`).
- `common/run_log.py`: structured per-stage runtime, GPU memory, and track statistics logging.

## Tracking Settings (`--modes`)

All six clips (`pour_lid`, `pen`, `stir`, `shoelace`, `paper_fold`, `shirt_fold`) are sampled at 10 fps, capped at 200 frames (`REF_FPS=10`, `REF_MAX_FRAMES=200`).

| Mode | Input Frames | Query Points | Notes |
| --- | --- | --- | --- |
| `rgb` | Full frame (method default size) | 1,152 sparse grid (32x24 at frame 0; 16x12 at 1/3 and 2/3) | Video-only baseline |
| `rgbd_fixed` | Full frame (method default size) | Same 1,152 sparse grid | iPhone LiDAR depth + intrinsics, fixed identity camera (methods that accept external depth) |
| `rgb_box512_dense`<br>`rgb_box704_dense` | Object box crop resized to long side 512 or 704 px | Every 4 recorded box px at the 3 reference query frames (~209k–220k points; SpatialTrackerV2 uses step 8, ~52k–55k points) | Keeps input near model training resolution while giving small objects much higher pixel coverage |
| `rgb_box704_dense_fps30` | Object box crop resized to long side 704 px, 30 fps | Same 3 reference pictures as 10 fps runs (~220k points) | DELTA only; frame-rate ablation on `pen` (338 frames) |
| `rgb_box_all` | Object box crop at native 1920x1440 pixels (no resize) | Every pixel of frame 0 (`pen` 1,171,456; `shoelace` 1,114,112; SpatialTrackerV2 uses step 8, ~17k–18k points) | All-pixel tracking inside the object bounding box |

## 1. Browse Existing Results (No GPU Needed)

1. Clone this repository.
2. Download the split data/results archives from the Google Drive link shared with you and unzip them in the repository root (each archive unpacks directly into `preprocessed_data/` and `<method>/results/` and merges cleanly):
   - `track3d_fullframe.zip` (~7.4 GB, **required**: the other two need its `clip.npz` files): `preprocessed_data/` (all 6 clips, including `crop.npz` for `pen` and `shoelace`) + full-frame sparse baselines (`rgb`, `rgbd_fixed`) + MotionCrafter & ZeroMSF scene-flow results.
   - `track3d_box_midres.zip` (~5.9 GB, optional): `crop.npz` + mid-resolution object bounding-box runs (`rgb_box512_dense`, `rgb_box704_dense`, and DELTA `rgb_box704_dense_fps30`).
   - `track3d_box_allpixels.zip` (~13.0 GB, optional): native-resolution all-pixel object bounding-box runs (`rgb_box_all`).

   Download them in the browser or with gdown:
   ```bash
   pip install gdown
   gdown <FILE_ID> -O track3d_fullframe.zip
   ```
   Then unzip in the repository root:
   ```bash
   unzip track3d_fullframe.zip
   unzip -o track3d_box_midres.zip      # optional
   unzip -o track3d_box_allpixels.zip   # optional
   ```
3. Launch the comparison viewer (opens at `http://localhost:8080`):
   ```bash
   bash viewer/run_viewer.sh --clip pen
   ```
   The first run creates `.venv/` from `viewer/requirements.txt` (requires Python 3.12+ or `uv`). Over SSH, forward the port with `ssh -L 8080:localhost:8080 <host>`.

Viewer controls:
- **Method / setting** selects any discovered run (lazy-loaded on demand; runs with >250k tracks load a fixed random 250k subset).
- **Show occluded points** renders positions predicted for points flagged as occluded (hollow circles in 2D, dark diamonds in 3D; TraceAnything has no occlusion head).
- **Only moving tracks**, **Motion threshold**, and **Max tracks shown** keep dense runs responsive.
- **Scale non-metric runs to LiDAR** aligns non-metric runs (TraceAnything) using median LiDAR depth.
- Validate all result archives offline without starting a server:
  ```bash
  bash viewer/run_viewer.sh --check
  ```

Separate viewers for the two scene-flow baselines (reusing `.venv`):
```bash
.venv/bin/python motioncrafter/view_motioncrafter.py --clip pen
.venv/bin/python zeromsf/view_zeromsf.py --clip paper_fold
```

## 2. Preprocess Raw Recordings (macOS Only)

Only needed to regenerate `preprocessed_data/` from `raw_data/<clip>.zip`. The raw recordings are not in the shared archives; `track3d_fullframe.zip` already contains the finished `preprocessed_data/`. The scripts use macOS AVFoundation via `common/stray_decode.swift` (needs the Xcode Command Line Tools) and Python with `numpy`, `pandas`, and `pillow`:

```bash
python3 -m pip install numpy pandas pillow

# 1. Decode full-frame 960x720 clips + LiDAR depth/intrinsics
python3 common/preprocess_stray.py

# 2. Export lossless native-resolution (1920x1440) box crops for clips in BOXES (pen, shoelace)
python3 common/export_crops.py
```

Pass `--clips pen` to process a single clip or `--overwrite` to rebuild existing outputs.

## 3. Re-Run Tracking Methods (Linux GPU)

Each method folder contains `setup_env.sh` (one-time offline-ready install of Miniforge, pinned upstream commit, and checkpoints under `<method>/work/`), `run_<method>.py`, and `run_<method>.sbatch` (works under Slurm `sbatch` or plain `bash`, forwarding all CLI arguments to the runner).

### Setup (once per method, needs internet)
```bash
# From the repository root; 5-15 minutes per method, caches everything under <method>/work/
(cd spatracker_v2 && bash setup_env.sh)   # or: delta, trackcraft3r, track4world, traceanything, motioncrafter, zeromsf
```

### Run experiments
Run these from the repository root. Each job script must run inside its own method folder, hence the `(cd ... && ...)`. Under Slurm, replace `bash` with `sbatch`.

```bash
# Round 1: full-frame sparse baselines on all 6 clips (default modes: rgb, plus rgbd_fixed where supported)
(cd spatracker_v2 && bash run_spatracker.sbatch)
(cd delta         && bash run_delta.sbatch)
(cd trackcraft3r  && bash run_trackcraft3r.sbatch)
(cd track4world   && bash run_track4world.sbatch)
(cd traceanything && bash run_traceanything.sbatch)

# Round 1: scene-flow baselines on all 6 clips
(cd motioncrafter && bash run_motioncrafter.sbatch)
(cd zeromsf       && bash run_zeromsf.sbatch)

# Round 2: mid-resolution box runs on pen
(cd spatracker_v2 && bash run_spatracker.sbatch    --clips pen --modes rgb_box512_dense rgb_box704_dense)
(cd delta         && bash run_delta.sbatch         --clips pen --modes rgb_box512_dense rgb_box704_dense rgb_box704_dense_fps30)
(cd trackcraft3r  && bash run_trackcraft3r.sbatch  --clips pen --modes rgb_box512_dense rgb_box704_dense)
(cd track4world   && bash run_track4world.sbatch   --clips pen --modes rgb_box512_dense rgb_box704_dense)
(cd traceanything && bash run_traceanything.sbatch --clips pen --modes rgb_box512_dense rgb_box704_dense)

# Round 2: mid-resolution box runs on shoelace (each method's better size on pen)
(cd spatracker_v2 && bash run_spatracker.sbatch    --clips shoelace --modes rgb_box512_dense)
(cd delta         && bash run_delta.sbatch         --clips shoelace --modes rgb_box704_dense)
(cd trackcraft3r  && bash run_trackcraft3r.sbatch  --clips shoelace --modes rgb_box704_dense)
(cd track4world   && bash run_track4world.sbatch   --clips shoelace --modes rgb_box704_dense)
(cd traceanything && bash run_traceanything.sbatch --clips shoelace --modes rgb_box512_dense)

# Round 2: native-resolution all-pixel box runs
(cd spatracker_v2 && bash run_spatracker.sbatch    --clips pen shoelace --modes rgb_box_all)
(cd delta         && bash run_delta.sbatch         --clips pen shoelace --modes rgb_box_all)
(cd trackcraft3r  && bash run_trackcraft3r.sbatch  --clips pen shoelace --modes rgb_box_all)
(cd track4world   && bash run_track4world.sbatch   --clips pen shoelace --modes rgb_box_all)   # needs an H200
(cd traceanything && bash run_traceanything.sbatch --clips pen shoelace --modes rgb_box_all)
```

Finished runs (`log.json` with `status == "ok"` and output files present) are automatically skipped on resume. This includes results unzipped from the shared archives: to redo one of those, delete its `<method>/results/<clip>/<mode>/` folder first.

### Hardware & Environment Notes
- **GPUs**: Tested on **NVIDIA A100 SXM 80GB** (CUDA 12.x driver). One exception: **Track4World `rgb_box_all`** requires an **NVIDIA H200 (141 GB)** (peaks at 110.3 GB on `pen` and 136.7 GB on `shoelace` even with `DA3Subchunks` and `lean_corr_blocks`).
- **Round 1 peak VRAM (A100 80GB)**: SpatialTrackerV2 ~60 GB, MotionCrafter 39 GB, Track4World 30 GB, TraceAnything 21 GB, DELTA 18 GB, TrackCraft3R 17 GB, ZeroMSF 7 GB.
- **Round 2 box peak VRAM**: SpatialTrackerV2 78 GB, DELTA 29–46 GB (512/704) / 74 GB (`rgb_box_all`), TraceAnything 15–26 GB (512/704) / 79 GB (`rgb_box_all`), Track4World 18–42 GB (512/704) / 110–137 GB (`rgb_box_all`, H200), TrackCraft3R 17–18 GB.
- **Compatibility**: Avoid Blackwell GPUs (B200, RTX 5090, RTX PRO 6000) with the pinned PyTorch 2.4 environments. On containers that expose all host cores with a vCPU cap, keep `OMP_NUM_THREADS` near the granted vCPU count (job scripts default to 8 or `SLURM_CPUS_PER_TASK`).

## 4. Result File Format

### Point Trackers (`<method>/results/<clip>/<mode>/`)
- `tracks.npz`:
  - `queries` `(N, 3)` as `[t, x, y]`, `tracks2d` `(T, N, 2)` float32, `tracks2d_orig` `(T, N, 2)` float32 in 1920x1440 full-frame pixels.
  - `tracks3d_world` `(T, N, 3)` (frame-0 camera OpenCV axes, meters for metric methods), `tracks3d_cam` `(T, N, 3)`, `track_depth` `(T, N)`, `vis` `(T, N)` (visible when `> 0.5`), `conf` `(T, N)`.
  - `c2w` `(T, 4, 4)`, `intrinsics` `(T, 3, 3)`, `frame_idx`, `timestamps`, `fps`, `size`, `orig_size`, `mode`, `settings`.
  - **Dense & box runs**: `track_depth`, `tracks3d_cam`, `tracks3d_world`, `vis`, `conf` are stored as `float16` (2D tracks stay `float32`). Box runs also include `box` `(x0, y0, x1, y1)` in 1920x1440 pixels and shift `queries`, 2D tracks, and `intrinsics` into full-frame coordinates (plus `model_size` when resized). In the shared box archives (`track3d_box_*.zip`), three mathematically redundant arrays (`tracks2d`, `tracks3d_cam`, `track_depth`) are omitted from `tracks.npz` to halve archive size without losing information (`tracks2d == tracks2d_orig`, `tracks3d_cam = inv(c2w) @ tracks3d_world`, `track_depth = tracks3d_cam[..., 2]`; `conf` is kept, and the viewer reads them directly).
- `result.npz`: per-frame `depths`, `intrinsics`, `extrinsics` (w2c), and `video` (downscaled to ≤336 px for viewer point clouds; dense runs omit track arrays here to stay compact; box runs cover the box region).
- `overlay.mp4`: 2D track preview (draws up to 2,000 tracks for dense runs; covers the box region for box runs).
- `log.json` & `gpu_trace.csv`: run config, timed stages, OOM fallback events, runtime, peak GPU/host memory, and track statistics.

### Scene-Flow Baselines
- **MotionCrafter** (`motioncrafter/results/<clip>/`): `<clip>.npz` (`point_map`, `scene_flow`, `valid_mask`, `deform_mask` at `(T, 384, 512, ...)`, model units, independent 25-frame windows) and `log.json`.
- **ZeroMSF** (`zeromsf/results/<clip>/f<a>_f<b>/`): `points_3d.npy`, `scene_flow.npy`, `img_colors.npy` at `384x512` (model units), input frames, and `log.json`.

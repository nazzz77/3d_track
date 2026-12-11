# 3D Point Tracking Baselines: Results & Demos

Evaluation of five 3D point trackers (SpatialTrackerV2, DELTA, TrackCraft3R, Track4World, TraceAnything) and two scene-flow methods (MotionCrafter, ZeroMSF) on six iPhone tabletop manipulation clips (`pour_lid`, `pen`, `stir`, `shoelace`, `paper_fold`, `shirt_fold`). For setup and reproduction commands, see [README.md](README.md).

---

## Round 1: Full-Frame Sparse Baselines (All 6 Clips)

### Experimental Design
- **Input**: Shared 10 fps frames (7.5 fps on the two longest clips to stay under 200 frames; 113–185 frames per clip) at each method's official default resolution.
- **Queries**: Identical 1,152 grid points per clip (32×24 on frame 0 plus 16×12 at 1/3 and 2/3 of the clip).
- **Modes**: `rgb` (video only) and `rgbd_fixed` (iPhone LiDAR depth + intrinsics with camera fixed at identity, for methods that accept external depth).

### Round 1 Demos (`pen` & `paper_fold`, video-only `rgb`)

About 4 s of `pen` and 5 s of `paper_fold` at recording speed:

| Method | `pen` | `paper_fold` |
| --- | --- | --- |
| SpatialTrackerV2 | <img src="docs/demos/spatracker_v2_pen.gif" width="360"> | <img src="docs/demos/spatracker_v2_paper_fold.gif" width="360"> |
| DELTA | <img src="docs/demos/delta_pen.gif" width="360"> | <img src="docs/demos/delta_paper_fold.gif" width="360"> |
| TrackCraft3R | <img src="docs/demos/trackcraft3r_pen.gif" width="360"> | <img src="docs/demos/trackcraft3r_paper_fold.gif" width="360"> |
| Track4World | <img src="docs/demos/track4world_pen.gif" width="360"> | <img src="docs/demos/track4world_paper_fold.gif" width="360"> |
| TraceAnything | <img src="docs/demos/traceanything_pen.gif" width="360"> | <img src="docs/demos/traceanything_paper_fold.gif" width="360"> |
| MotionCrafter | <img src="docs/demos/motioncrafter_pen.gif" width="360"> | <img src="docs/demos/motioncrafter_paper_fold.gif" width="360"> |
| ZeroMSF | <img src="docs/demos/zeromsf_pen.gif" width="360"> | <img src="docs/demos/zeromsf_paper_fold.gif" width="360"> |

- **Point trackers**: White dots stay still (frame-0 grid); colored dots with short trails move >40 px (at 1920×1440) during the segment. Color encodes query position; occluded points are hidden.
- **MotionCrafter**: Per-pixel next-frame flow magnitude (red = small, yellow = large).
- **ZeroMSF**: Frame-to-frame 3D flow (+1.0 s) from a single anchor frame (frame 231 in `pen`, 208 in `paper_fold`), viewed 12° off-axis.

### Motion Localization

Share of tracks moving >60 px (in 1920×1440 pixels) from their query position at some point across all clips:

| Method | `rgb` | `rgbd_fixed` |
| --- | --- | --- |
| TraceAnything | 8% | — |
| SpatialTrackerV2 | 10% | 10% |
| DELTA | 20% | 20% |
| Track4World | 21% | — |
| TrackCraft3R | 24% | 27% |

Moving tracks over time for each video-only run (columns), one clip per row; each row plays its clip at recording speed and loops on its own. Dots are visible moving tracks with a 10-frame trail, colored by query position:

![pour_lid: moving tracks per method](docs/demos/moving_tracks_pour_lid.gif)
![pen: moving tracks per method](docs/demos/moving_tracks_pen.gif)
![stir: moving tracks per method](docs/demos/moving_tracks_stir.gif)
![shoelace: moving tracks per method](docs/demos/moving_tracks_shoelace.gif)
![paper_fold: moving tracks per method](docs/demos/moving_tracks_paper_fold.gif)
![shirt_fold: moving tracks per method](docs/demos/moving_tracks_shirt_fold.gif)

- DELTA, Track4World, and SpatialTrackerV2 keep moving tracks localized on the hands and manipulated objects, with SpatialTrackerV2 showing fewer of them; TrackCraft3R also moves static objects (e.g., bowls); TraceAnything misses most of the paper fold.
- Large deformable tasks (`paper_fold`, `shirt_fold`) were tracked well, but small/thin objects (`pen`, `shoelace`) had only ~5–6 sparse query points landing on the pen (and ~30 on the shoe/laces) at low input resolution.

### Scene-Flow Baselines (MotionCrafter & ZeroMSF)

Run with official defaults at 512×384 (no point identities or occlusion output, so not directly comparable as long-range tracks):

![Flow magnitude on each clip's anchor frame (rows) for MotionCrafter and the three ZeroMSF pairs (columns)](docs/scene_flow.png)

| Clip | ZeroMSF moving pixels (+0.1 / +0.3 / +1.0 s) | Background flow | Scale change |
| --- | --- | --- | --- |
| `pour_lid` | 11 / 11 / 12% | 0.2 / 0.3 / 0.4% | 2% |
| `pen` | 13 / 14 / 10% | 0.2 / 0.2 / 0.3% | 5% |
| `stir` | 8 / 9 / 8% | 0.1 / 0.2 / 0.2% | 3% |
| `shoelace` | 0 / 10 / 22% | 0.1 / 0.2 / 0.2% | 2% |
| `paper_fold` | 12 / 34 / 52% | 0.4 / 0.5 / 0.4% | 4% |
| `shirt_fold` | 70 / 88 / 82% | 0.5 / 1.4 / 2.7% | 19% |

Both localize motion cleanly on hands and manipulated objects while keeping the background still (MotionCrafter has sharper edges than ZeroMSF).

---

## Round 2: High-Resolution Bounding-Box & All-Pixel Tracking (`pen` & `shoelace`)

### Experimental Design
To test whether tracking failures on small objects were due to low resolution, we ran several additional experiments:
- **Lossless native-resolution box crops**: Cut directly from the recorded 1920×1440 video without resampling, covering each object's full range of motion (`pen`: 1408×832, 113 frames; `shoelace`: 1088×1024, 135 frames).
- **Resolution sweep (`rgb_box512_dense`, `rgb_box704_dense`)**: Box resized to long side 512 or 704 px (near model training sizes), 10 fps, queries every 4 recorded px at the 3 reference query frames. All 5 methods ran both 512 and 704 on `pen`; on `shoelace`, each method ran its best mid-res setting from `pen` (512 for SpatialTrackerV2 & TraceAnything; 704 for DELTA, Track4World & TrackCraft3R).
- **Native all-pixel tracking (`rgb_box_all`)**: Unresized box at 10 fps, tracking **every single pixel of frame 0**.
- **Frame-rate ablation (`rgb_box704_dense_fps30`)**: DELTA `704×416` on `pen` at full 30 fps (338 frames).
- **Occluded points kept & visualized**: Every method outputs all points in every frame; occluded points are never dropped and are shown explicitly as grey dots / hollow circles in the Round 2 demos below and in the viser viewer (`Show occluded points`).
- **3D caveat for off-center boxes**: Monocular methods assume the principal point sits at the center of the cropped box (141 px off-center for `pen`, 259 px for `shoelace`), tilting 3D rays by ~6° / ~11°. 2D tracking is unaffected.

### 1. Native-Resolution All-Pixel Tracking with Motion Trails (`rgb_box_all`)

Every pixel starting on the object at frame 0 is drawn at its predicted location (**color** = visible, encoded by frame-0 x-coordinate; **grey** = marked occluded). One representative track per 16×16 px cell (`pen`) or 32×32 px cell (`shoelace`) also displays its 0.8 s motion trail (when spanning ≥12 px) and endpoint circle (**filled** = visible, **hollow** = occluded).

#### `pen` — All 12,799 pure-pen pixels (SpatialTrackerV2: 199 points at step 8)
![pen all-pixel native box tracking with trails](docs/demos/pen_allpx_dots.gif)

#### `shoelace` — All 120,548 white shoe & lace pixels (SpatialTrackerV2: 1,879 points at step 8)
![shoelace all-pixel native box tracking with trails](docs/demos/shoelace_allpx_dots.gif)

- **Track4World** performs best at native resolution: clean trajectories on `pen`; on `shoelace`, the static shoe stays clean while moving lace segments near the hands are partially tracked before heavy finger occlusion turns them grey.
- **DELTA** and **SpatialTrackerV2** break down when pushed far beyond their training resolution (`1408×832` / `1088×1024`): DELTA predicts almost no motion (`trails 0/89` on `pen`, `0–6/239` on `shoelace`), leaving the entire pen and most of the shoe grey/occluded in place.
- **TrackCraft3R** exhibits jitter across both moving pens and static shoes.
- **TraceAnything** has no occlusion prediction and drifts/smears off both objects at native resolution.

### 2. Full Resolution-Ladder Comparison (Frame-0 Queries, All 5 Methods)

Uniformly comparing frame-0 queries across all resolution tiers (one representative track per 16 px / 32 px cell, 0.8 s trails, filled = visible, hollow = occluded):

#### `pen` — Full frame (1,152) vs. Box 512 vs. Box 704 vs. Native All-Pixel (1408×832)
![pen 5x4 full resolution comparison](docs/demos/pen_full_compare.gif)

#### `shoelace` — Full frame (1,152) vs. Best Mid-Res Box (512/704) vs. Native All-Pixel (1088×1024)
![shoelace 3x5 full resolution comparison](docs/demos/shoelace_full_compare.gif)

- **Higher resolution helps—up to each model's training scale**: Cropping around the object and resizing to `512` or `704` clearly improves both **DELTA** (704) and **Track4World** (512 & 704) on `pen`, and slightly improves **SpatialTrackerV2** (512). Going past 704 to native `1408×832` improves none of them: **Track4World** stays close to its best accuracy (61% → 56% on the pen at `1.6–3.6 s`), **DELTA** collapses (55% → 23%), **TraceAnything** drifts further off the pen (12% → 4%), and **SpatialTrackerV2** stays weak (25% → 24%).

### 3. Frame-Rate Ablation: 10 fps vs. 30 fps (DELTA `704×416` on `pen`)

![DELTA 10 fps vs 30 fps on pen](docs/demos/pen_delta_10_vs_30fps.gif)

- Increasing frame rate from 10 fps (113 frames) to 30 fps (338 frames) triples runtime with minimal visual improvement—points lost during fast grasp/occlusion behave similarly at both frame rates (55% vs. 53% on the pen at `1.6–3.6 s`). Static background drift is larger at 30 fps (2.8 → 9.6 px).

### 4. Quantitative `pen` Evaluation (Frame-0 Tracks)

Measured over frame-0 tracks starting on the pen. `on-pen` = share of tracks staying on the pen mask during each time window (`1.6–3.6 s` covers the grasp and the move to the table; a point that never moves scores 24% there); `vis@on` / `vis@off` = predicted visibility when on vs. off the pen; `door` = static background jitter and drift:

| Method & Mode | Pen tracks | `0.1–0.5 s` on pen | `0.6–1.5 s` on pen | `1.6–3.6 s` on pen | `vis@on` | `vis@off` | Static door jitter / drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Track4World** `rgb_box704_dense` (704×448) | 1,282 | 99% | 99% | **61%** | 91% | 38% | 0.3 / 0.3 px |
| **Track4World** `rgb_box512_dense` (512×320) | 1,285 | 99% | 98% | **60%** | 94% | 38% | 0.3 / 0.7 px |
| **Track4World** `rgb_box_all` (1408×832) | 20,508 | 98% | 98% | **56%** | 84% | 35% | 0.3 / 1.0 px |
| **DELTA** `rgb_box704_dense` (704×416) | 1,284 | 99% | 99% | **55%** | 90% | 66% | 0.2 / 2.8 px |
| **DELTA** `rgb_box512_dense` (512×304) | 1,283 | 99% | 99% | 49% | 97% | 71% | 0.2 / 3.4 px |
| **DELTA** `rgb_box_all` (1408×832) | 20,508 | 97% | 98% | 23% | 56% | 3% | 0.2 / 2.5 px |
| **SpatialTrackerV2** `rgb_box512_dense` (512×304) | 322 | 97% | 96% | 30% | 95% | 21% | 0.4 / 1.5 px |
| **SpatialTrackerV2** `rgb_box704_dense` (704×416) | 322 | 97% | 97% | 25% | 98% | 21% | 0.4 / 1.6 px |
| **SpatialTrackerV2** `rgb_box_all` (1408×832, step 8) | 319 | 98% | 98% | 24% | 99% | 17% | 0.5 / 1.1 px |
| **TrackCraft3R** `rgb_box_all` (1408×832) | 20,508 | 63% | 66% | 15% | 98% | 81% | 2.4 / 2.4 px |
| **TrackCraft3R** `rgb_box704_dense` (704×416) | 1,284 | 48% | 55% | 11% | 96% | 77% | 2.5 / 2.9 px |
| **TraceAnything** `rgb_box512_dense` (512×304) | 1,283 | 48% | 48% | 12% | 100% | 100% | 0.0 / 0.2 px |
| **TraceAnything** `rgb_box_all` (1408×832) | 20,508 | 42% | 29% | 4% | 100% | 99% | 0.0 / 0.5 px |

### Observations
1. **Bounding-box cropping + dense queries makes `pen` trackable for the top methods**: Track4World (`rgb_box704_dense` 61%, `rgb_box_all` 56%) and DELTA (`rgb_box704_dense` 55%) follow more than half of the pen points from the bowl to the table, against 24% for points that never move. Background drift is low for Track4World (0.3–1.0 px) and higher for DELTA (2.8 px).
2. **Input resolution has a sweet spot**: Mid-resolution crops (`512`–`704` px long side) give the best accuracy for DELTA, SpatialTrackerV2, and TraceAnything; feeding unresized `1408×832` / `1088×1024` crops causes DELTA and TraceAnything to collapse, while only Track4World generalizes cleanly to native resolution.
3. **Occlusion behavior varies widely**: When points lose the object, SpatialTrackerV2 and Track4World flag most lost tracks as occluded, whereas DELTA and TrackCraft3R often keep marking lost/drifted points as visible; TraceAnything outputs no occlusion signal.
4. **Heavy occlusion on thin deformable objects (`shoelace`) remains the main bottleneck**: Even with native-resolution all-pixel crops, repeated hand-over-lace occlusions still break lace tracks across all five methods.

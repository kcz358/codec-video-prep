# codec-video-prep (v0.2.9)

## Full-coverage codec merging

This path uniformly samples source frames, re-encodes them as lossless RGB HEVC
without B frames, initializes complete32×32 blocks, then merges adjacent
same-frame regions using GOP-wide lowest summed bitcost first.
Every region becomes one 32×32 RGB tile; no frame or spatial region is dropped.
The default `metadata_source="encoder"` exports final CU, motion/reference and
spatial CABAC bitcost during the same x265 encode. Merging uses bitcost alone,
without motion matching or RGB prediction-error checks. Adaptive grouping caches
encoded pixels and spatial bitcost in a temporary file, computes the threshold
over the complete sampled video, then reads and merges one group at a time.
It encodes once and performs no second decode with encoder metadata.

```python
from codec_video_prep import CodecMergeConfig, iter_codec_merge

config = CodecMergeConfig(
    num_sampled_frames=1024,
    max_pixels=360448,
    encoder_preset="fast",
    thread_count=1,
    encoder_threads=4,
    encoder_frame_threads=4,
    encoder_wpp=True,
    max_region_size=256,
    merge_workers=1,
    metadata_source="encoder",
)
for gop in iter_codec_merge("/path/to/video.mp4", config):
    tiles = gop.tiles_rgb               # uint8 [tokens, 32, 32, 3], RGB
    regions = gop.regions               # [tokens, 5]: sample index, y, x, h, w
    source_ids = gop.frame_ids          # original source frame indices
    timestamps = gop.frame_timestamps   # source IDs / source FPS, seconds
    offsets = gop.frame_tile_offsets    # slice tiles belonging to each frame
```

The merge results also provide the original canvas contract: `canvases_rgb`
contains RGB canvases at the prepared frame resolution, `src_patch_positions`
contains one `(source_frame_id, h, w)` entry per raster-ordered16×16 canvas
slot, and `summary` includes `hb_wb`, source `fps`, and `group_specs`.
Canvas arrays are packed lazily and cached. `images_per_group=2` pads each GOP's
canvas count to a multiple of two; unused slots are black with positions `-1`.
No populated tile is truncated or duplicated to meet this packing multiple.
`CodecMergeConfig(return_full_frames=True)` additionally returns
`full_frames_rgb[F,H,W,3]`: resized source RGB before pooling, suitable for
reconstruction targets. It reuses encoder-held pixels without another decode.
The default is false; iterator users retain target pixels for the current group.

Each pooled tile's four16×16 patches form a2×2 layout centered on its original
region. For a region `(y,x,h,w)`, its patch-grid anchor is
`((y+h/2)//16-1, (x+w/2)//16-1)`, with local2×2 offsets added. Unpooled32×32
regions retain their original patch coordinates. Consumers must preserve each
tile's2×2 identity rather than infer it from even/odd source coordinates.
`src_region_indices` maps each raster-ordered32×32 canvas slot to `regions`;
padding is `-1`. Region sizes are needed only when expanding a pooled latent
back over its original area for reconstruction.

Existing in-memory callers can select merging with the same result fields:

```python
from codec_video_prep import run_preinfer_memory

result = run_preinfer_memory("/path/to/video.mp4", merge_config=config,
    frame_sampling_mode="uniform_count", num_sampled_frames=1024,
    patch=16, block_size=2, start=10.0, end=60.0)
canvases = result.canvases_rgb
positions = result.src_patch_positions
regions = result.regions
```

Without `merge_config`, `run_preinfer_memory` retains its original selection
behavior. Merge sampling accepts the existing frame sampling and clip bounds;
encoder and merging settings belong to `CodecMergeConfig`. Selection-only
arguments such as `retain_ratio` and `score_source` are rejected in merge mode.

`run_codec_merge_memory(video, config)` collects the same results into one
array and includes `gop_frame_offsets`. Prefer the iterator for long videos.
Both APIs accept optional sorted unique `frame_ids` to reuse an existing
sampler. `iter_encoded_gops(video, sample_fps, config, source_frame_ids,
source_fps)` processes a previously prepared HEVC file without re-encoding.
Encoded input must use a constant frame rate, closed GOPs, no B frames, and
dimensions aligned to32. Set the encoder time base explicitly for low FPS.

The minimum GOP token count is `ceil(video_packet_bits / (32*32*24))`.
This caps token reduction at the measured RGB byte compression ratio. It is
a numerical budget convention, not an equivalence of bits and visual tokens.
Geometric limits, protected group starts and I frames can prevent reaching the budget.
Bitcost merges have no pixel-distortion threshold.

Merge grouping defaults to `adaptive_gop=True`, `adaptive_gop_gamma=0.0` and
`adaptive_gop_percentile=75.0`. It reuses selection's adaptive grouping rule:
sum each sampled frame's final spatial bitcost, then split before a frame whose
cost is strictly above the whole-video percentile once `min_gop_frames=8`
frames have accumulated. A positive gamma supplies an absolute threshold in bits
instead; `max_gop_frames=64` also forces a split. The tail may be shorter than
the minimum. Group starts remain full-resolution32×32 tiles even when encoded
as P frames; `picture_types` preserves actual encoder output. Existing I frames
inside a group also remain protected. Each group's token budget uses the sum of
its actual packet bits; an adaptive group is not an independently decodable GOP.

Set `adaptive_gop=False` to merge the original encoded GOPs as they arrive,
without whole-video caching. Encoding retains the experimental `medium`,
lossless, ref3, scenecut40, keyint64/min-keyint8 policy. `fast` reduces encode time but can increase packet
bits and final token counts. `encoder_threads`, `encoder_frame_threads` and
`encoder_wpp` configure x265 independently of source decoder `thread_count`.
Unset encoder counts inherit `thread_count`; WPP defaults off.

Set `encoder_merge_prefetch=1` to encode and decode upcoming GOPs on a
background thread while the calling thread caches them, or merges them when
adaptive grouping is disabled. Zero
preserves serial execution. Results retain their original order; the queue
is bounded by this GOP count, with one additional GOP possibly held by the
producer. This works inside PyTorch DataLoader daemon workers without
spawning child processes or copying RGB through IPC. Keep `merge_workers=1`
for encoder metadata. Larger queues retain more RGB and metadata in memory.

The iterator prints one aggregate `[timing]` line per video with rank and
worker PID. `total` sums iterator advances, excluding time the consumer holds
results; encoding and merging stage times can overlap with prefetch enabled.
Lazy canvas construction records `canvas_build` in the same summary. Early
iterator closure reports only consumed GOPs with `complete=0`.

Encoder metadata requires patched x265 libraries bundled in the wheel.
`build_dependencies/ffmpeg` and `build_dependencies/x265` hold the local
installed headers and libraries; these build artifacts are ignored by Git.
Changing only Python/C++ bindings can reuse them without rebuilding codecs:

```bash
CODEC_BUILD_PYTHON=/path/to/python bash scripts/build_codec_merge_wheel.sh /path/to/new-wheelhouse
```

The build script defaults to `wheelhouse/` and removes its temporary objects
after building. It refuses to overwrite an existing wheel. FFmpeg and x265
build scripts default to `build_dependencies/ffmpeg` and `build_dependencies/x265`,
reuse complete installations, and remove temporary source/object directories.
To rebuild after changing codec patches, select a new installation directory
with `CODEC_FFMPEG_ROOT` or `CODEC_X265_ROOT`. `CODEC_FFMPEG_ROOT` also
accepts an explicit patched FFmpeg installation. These dependencies are
platform-specific; compile them again when changing architecture/platform.

Use `merge_workers=1` with encoder streaming; PyTorch DataLoader workers can
process different videos concurrently. Decoding remains necessary for source
pixels. The encoder metadata path reports `encoded_decode=0`. Adaptive results
begin after the whole sampled video has been encoded and cached. The RGB chunk
bound is `decode_chunk_frames`; encoder lookahead and current groups add a bounded
number of retained frames. Temporary storage scales with sampled video size.

The exported bitcost measures final arithmetic coding state, rather than the
old decoder's byte-granularity consumption. It is not a rate-distortion search
estimate. Small spatial attribution differences can change greedy merge
boundaries. The token floor uses actual emitted Annex-B NAL bytes, including
in-band parameter headers, rather than an estimate. This can produce slightly
more tokens than the old MP4 packet accounting.

Set `metadata_source="decoder"` for the comparison path that writes a temporary
HEVC file, decodes codec metadata, and then merges GOPs. This path supports
`merge_workers>1` through a bounded CPU process pool; inside a DataLoader worker,
use `merge_workers=1`. For WPP input, keep metadata extraction at
`thread_count=1` because the patched decoder's slice threading changes CABAC
boundary attribution. `encode_sampled_video` keeps an explicit encoded artifact;
`iter_encoded_gops` uses decoder metadata on already prepared videos.

Benchmark the complete path without visualization overhead:

```bash
python scripts/benchmark_codec_merge.py --video /path/to/video.mp4 \
  --output /path/to/new-results --frames 1024 2048 \
  --preset fast --threads 1 --encoder-threads 4 \
  --encoder-frame-threads 4 --encoder-wpp --merge-workers 1
```

## In-memory API

Use `run_preinfer_memory` to return NumPy arrays without creating canvas images,
NPY files, metadata JSON, or an output directory:

```python
from codec_video_prep import run_preinfer_memory

result = run_preinfer_memory(
    "/path/to/video.mp4",
    frame_sampling_mode="fps",
    sample_fps=4,
    start=10.0,
    end=20.0,
)

canvases = result.canvases_rgb
positions = result.src_patch_positions
frame_ids = result.frame_ids
metadata = result.summary
```

`start` and `end` are optional seconds in the original video. The range is
`[start, end)`; omitted bounds use the video boundaries. Returned frame IDs
refer to the original video.

Codec-aware video preprocessing for training and inference. Extracts codec-level bitcost information from **H.264 / HEVC / VP9** videos and turns them into patch-canvases ready for downstream vision models.

## What it does

- **Pixel-capable patched FFmpeg decoder** – Instruments the H.264 / HEVC / VP9 decoder to export per-macroblock (H.264) or per-CTU (HEVC) **bitcost** maps while keeping normal reconstruction available.
- **Fast C++ extension** (`cv_reader_fast`) – Runs selected-frame decoding and codec-feature collection in the same scan, returning both BGR pixels and bitcost data as NumPy arrays.
- **Readiness grouping** – Groups frames by compressibility (bitcost) so that hard-to-decode regions get more patches.
- **Top-K patch selection** – Selects the most informative 2×2 patch blocks from each group and packs them into JPG/PNG canvases.
- **One-command pipeline** – From a raw video to a folder of canvases + metadata in a single call.

---

## Install

### From PyPI (recommended)

```bash
python -m pip install codec-video-prep
```

Verify the installation:

```bash
codec-video-prep-doctor
```

### From wheel file

```bash
python -m pip install codec_video_prep-0.2.5-*.whl
```

### Build from source

1. Build the pixel-capable patched FFmpeg shared libraries:

   ```bash
   bash build_pixel_ffmpeg.sh
   ```

   This is the primary build path. It preserves reconstructed pixels and exposes codec bitcost data, which lets `cv_reader_fast` fetch pixels and codec features in one decode scan.

2. Build and install the Python package:

```bash
python -m pip install -e .
```

---

## CLI Usage (`codec-video-prep`)

### Quick start

```bash
codec-video-prep \
  --video /path/to/video.mp4 \
  --out_dir ./preinfer_out \
  --num_sampled_frames 1024 \
  --group_size 32 \
  --images_per_group 4 \
  --patch 14 \
  --max_pixels 153664
```

### Full parameter list

#### Input / Output

| Parameter | Default | Description |
|---|---|---|
| `--video` | **required** | Path to input video file |
| `--start` / `--end` | unset | Optional segment boundaries in seconds (`start` inclusive, `end` exclusive) |
| `--out_dir` | **required** | Output directory for canvases and metadata |
| `--canvas_format` | `jpg` | Canvas image format: `jpg`, `png`, or `npy` |
| `--save_mask_video` | `False` | Save a side-by-side mask visualization video |

#### Frame Sampling

| Parameter | Default | Description |
|---|---|---|
| `--frame_sampling_mode` | `uniform_count` | How to sample frames: `fps`, `uniform_count`, `pkt_peak` |
| `--sample_fps` | `4.0` | Target FPS when `frame_sampling_mode=fps` |
| `--num_sampled_frames` | `1024` | Exact number of frames to uniformly sample when `frame_sampling_mode=uniform_count` |
| `--avoid_keyframes` / `--no_avoid_keyframes` | `True` | Shift sampled frames away from keyframes to avoid decoder drift |

#### Grouping

| Parameter | Default | Description |
|---|---|---|
| `--grouping_mode` | `readiness` | Grouping strategy: `readiness` (dynamic) or `fixed` (fixed-size) |
| `--group_size` | `32` | Max frames per group (for `fixed` mode or readiness window) |
| `--images_per_group` | `4` | Number of patch canvases to extract per group |
| `--min_group_frames` | `8` | Minimum frames per readiness group |
| `--max_group_frames` | `64` | Maximum frames per readiness group |

#### Readiness Threshold (when `--grouping_mode readiness`)

| Parameter | Default | Description |
|---|---|---|
| `--readiness_sum_threshold_mode` | `legacy` | Threshold mode: `legacy`, `auto`, `fixed`, `clamped_sqrt_bpppf` |
| `--readiness_sum_threshold` | `0.0` | Fixed threshold (used by `legacy` and `fixed` modes) |
| `--readiness_norm_sum_threshold` | `2250000.0` | Normalized threshold (used by `clamped_sqrt_bpppf` mode) |
| `--readiness_coverage_bins` | `3` | Minimum temporal bins that selected patches must cover |
| `--readiness_delta_ratio` | `0.05` | Stop extending group when score gain drops below this ratio |

#### Resolution

| Parameter | Default | Description |
|---|---|---|
| `--patch` | `14` | Vision model patch size (e.g. 14 for ViT) |
| `--max_pixels` | `153664` | Max pixels per canvas (resize limit) |
| `--max_dim` | `616` | Max dimension (width or height) before resize |
| `--block_size` | `2` | Block size for patch grouping (2×2 or 3×3) |
| `--no_resize` | `False` | Disable resize entirely |

#### Bitcost Scoring

| Parameter | Default | Description |
|---|---|---|
| `--bitcost_grid` | `adaptive` | Bitcost granularity: `sub`, `mb`, `ctu`, `adaptive` |
| `--bitcost_pct` | `99.0` | Percentile for bitcost normalization |
| `--bitcost_log_scale` / `--no_bitcost_log_scale` | `True` | Apply log scale to bitcost scores |
| `--disable_target_only` | `False` | Disable decoder-internal target-frame-only bitcost pruning |

#### Decode Backend

| Parameter | Default | Description |
|---|---|---|
| `--decode_backend` | `cv_reader_pixels` | Decoder backend: `ffmpeg_native` or `cv_reader_pixels` |
| `--parallel_segments` | `0` | Number of parallel decode segments (0 = serial) |
| `--threads_per_segment` | `4` | FFmpeg thread count per segment worker |
| `--segment_guard_frames` | `30` | Extra frames around segment boundaries for keyframe-seek safety |
| `--thread_type` | `slice` | FFmpeg decoder thread type: `auto`, `slice`, or `frame` |
| `--thread_count` | `1` | FFmpeg decoder thread count for `cv_reader_fast` |

### CLI Example: Reproduce legacy benchmark settings

```bash
for id in 001 002 003 004 005 006 007 008 009 010; do
  codec-video-prep \
    --video /path/to/${id}.mp4 \
    --out_dir ./output/${id} \
    --num_sampled_frames 512 \
    --group_size 32 \
    --images_per_group 4 \
    --patch 14 \
    --max_pixels 313600 \
    --min_group_frames 8 \
    --max_group_frames 128 \
    --bitcost_grid sub \
    --grouping_mode readiness \
    --frame_sampling_mode uniform_count \
    --readiness_sum_threshold_mode auto \
    --decode_backend cv_reader_pixels \
    --no_avoid_keyframes \
    --parallel_segments 32 \
    --threads_per_segment 1 \
    --disable_target_only
done
```

### Output files

After running, the output directory contains:

| File | Description |
|---|---|
| `canvas_*.jpg` | Packed patch canvases |
| `meta.json` | Full metadata, config, timing breakdown, and group info |
| `frame_ids.npy` | Sampled frame indices |
| `src_patch_position.npy` | Source patch positions `(group, patch, y1, x1, y2, x2)` |

### Decode backends

Two decode backends are available:

| Backend | Description | Best for |
|---------|-------------|----------|
| `cv_reader_pixels` (default) | Single-pass decode via `cv_reader_fast` that returns **both** bitcost and BGR pixels | Recommended path |
| `ffmpeg_native` | FFmpeg subprocess pixel decode + `cv_reader_fast` bitcost scan | Compatibility/debugging |

Use the default backend explicitly:

```bash
codec-video-prep --decode_backend cv_reader_pixels ...
```

### Parallel segment decoding

For long videos with dense frame sampling, the `cv_reader_fast` scan can be split into N parallel decode segments using `ProcessPoolExecutor`:

```bash
codec-video-prep \
  --decode_backend cv_reader_pixels \
  --parallel_segments 4 \
  --threads_per_segment 4 \
  --segment_guard_frames 30 \
  ...
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--parallel_segments` | `0` (disabled) | Number of parallel segments. Set to `0` or `1` to use serial decoding. |
| `--threads_per_segment` | `4` | FFmpeg `thread_count` inside each worker process. |
| `--segment_guard_frames` | `30` | Extra frames decoded before/after each segment boundary to compensate for seek-to-keyframe inaccuracy. |

> **Note:** Parallel segment decoding incurs process-spawn overhead. For short clips (< a few thousand frames) serial decoding is usually faster. The benefit appears on long videos with dense sampling (e.g. 10k+ frames).

---

## Python API

### High-level one-shot call (`run_preinfer`)

```python
from codec_video_prep import run_preinfer

result = run_preinfer(
    video="/path/to/video.mp4",
    out_dir="./preinfer_out",
    num_sampled_frames=1024,
    group_size=32,
    images_per_group=4,
    patch=14,
    max_pixels=153664,
    min_group_frames=8,
    max_group_frames=64,
    bitcost_grid="adaptive",
    decode_backend="cv_reader_pixels",   # or "ffmpeg_native"
    parallel_segments=4,                  # 0 = serial
    threads_per_segment=4,
    segment_guard_frames=30,
)

print(result.out_dir)       # output directory path
print(result.meta_path)     # path to meta.json
print(result.canvas_files)  # list of canvas image paths
print(result.timings)       # dict of timing breakdowns
```

**All parameters mirror the CLI arguments.**

### Using `PreinferConfig` directly

```python
from codec_video_prep import run_preinfer_config, PreinferConfig

cfg = PreinferConfig(
    video="/path/to/video.mp4",
    out_dir="./preinfer_out",
    num_sampled_frames=512,
    group_size=32,
    images_per_group=4,
    patch=14,
    max_pixels=313600,
    decode_backend="cv_reader_pixels",
    parallel_segments=32,
    threads_per_segment=1,
)

result = run_preinfer_config(cfg)
```

### Low-level fast decoder (`cv_reader_fast`)

```python
from codec_video_prep import cv_reader_fast

# Decode ALL frames with bitcost export
frames = cv_reader_fast.read_video_fast(
    path="/path/to/video.mp4",
    thread_count=16,
    export_bitcost=1,
    thread_type="auto",   # "auto" selects "slice" when export_bitcost=1
)

# Decode SELECTED frames only (bitcost + optional pixels)
selected = cv_reader_fast.read_video_fast_selected(
    path="/path/to/video.mp4",
    frame_ids=[0, 30, 60, 90],
    thread_count=16,
    export_bitcost=1,
    export_pixels=1,      # also return BGR pixels
    out_w=224,            # optional resize width
    out_h=224,            # optional resize height
    thread_type="slice",  # recommended for bitcost stability
)

# Segment seek + decode (used internally for parallel workers)
segment = cv_reader_fast.read_video_fast_selected_segment(
    path="/path/to/video.mp4",
    frame_ids=[30, 60, 90],
    seek_frame=0,         # seek target (decoder lands on nearest keyframe before this)
    end_frame=120,        # stop after this frame index
    thread_count=4,
    export_bitcost=1,
    export_pixels=1,
    out_w=224,
    out_h=224,
)
```

Each returned frame dict contains:

| Key | Type | Description |
|---|---|---|
| `frame_idx` | `int` | Frame index |
| `pict_type` | `str` | `'I'`, `'P'` or `'B'` |
| `width` / `height` | `int` | Frame resolution |
| `codec_name` | `str` | Decoder name (`h264`, `hevc`, `vp9`, ...) |
| `bitcost` | `dict` | MB/CTU bitcost arrays (when `export_bitcost=1`) |
| `pixels` | `np.ndarray` | `(H, W, 3)` uint8 BGR array (when `export_pixels=1`) |

The `bitcost` dict has one or more of these keys depending on codec and grid:

| Key | Shape | Description |
|---|---|---|
| `mb_bit_cost` | `(mb_h, mb_w)` | Macroblock-level bitcost (H.264) |
| `ctu_bit_cost` | `(ctu_h, ctu_w)` | CTU-level bitcost (HEVC/VP9) |
| `sub_mb_bit_cost` | `(sub_h, sub_w)` | Sub-block bitcost (finer granularity) |

### Important: Threading mode for bitcost

When `export_bitcost=1`, always use `thread_type="slice"` (or `"auto"` which automatically selects `"slice"` for HEVC/H.264). **Frame threading (`"frame"`) can drop `opaque_ref` under the `bitcost_only` patch**, causing some frames to return empty bitcost.

```python
# Correct — stable bitcost
selected = cv_reader_fast.read_video_fast_selected(
    path="video.mp4",
    frame_ids=[0, 10, 20],
    export_bitcost=1,
    thread_type="slice",
)

# Risky — may lose bitcost on some frames
selected = cv_reader_fast.read_video_fast_selected(
    path="video.mp4",
    frame_ids=[0, 10, 20],
    export_bitcost=1,
    thread_type="frame",
)
```

---

## Project structure

```
├── src/codec_video_prep/    # Main Python package
│   ├── __init__.py          # Package exports
│   ├── api.py               # run_preinfer() entrypoint
│   ├── cli.py               # codec-video-prep CLI
│   ├── config.py            # PreinferConfig
│   ├── doctor.py            # codec-video-prep-doctor diagnostics
│   └── libs/                # Bundled FFmpeg shared libraries
├── src/compressed_video_preinfer/  # Backward-compatible alias
├── codec_selector/          # Frame sampling / grouping / patch selection
│   ├── core/                # Pipeline, probe, decode, config
│   ├── plugins/             # Extensible samplers, scorers, groupers
│   └── codec_patch_gop/     # Legacy GOP-based utilities
├── native/                  # C++ Python extension
│   └── cv_reader_fast.cpp   # Fast decoder with bitcost + pixel export
├── ffmpeg_patch/            # FFmpeg source patches
│   └── bitcost_only/        # Main pixel-capable patches (H.264 + HEVC + VP9)
├── scripts/                 # Build scripts
│   └── build_all_manylinux_*.sh
├── build_pixel_ffmpeg.sh    # Builds the patched FFmpeg used by wheels/source installs
├── setup.py                 # setuptools build (C++ extension + FFmpeg libs)
├── pyproject.toml           # PEP 517 project metadata
└── README.md                # This file
```

---

## Build a manylinux wheel

The manylinux scripts use `build_pixel_ffmpeg.sh` by default, so wheels are built with the one-scan pixel + bitcost decoder path.

```bash
# Build cp310 first (compiles FFmpeg)
PY_TAG=cp310-cp310 bash scripts/build_manylinux_wheel.sh

# Build remaining versions reusing FFmpeg
REUSE_FFMPEG=1 PY_TAG=cp311-cp311 bash scripts/build_manylinux_wheel.sh
REUSE_FFMPEG=1 PY_TAG=cp312-cp312 bash scripts/build_manylinux_wheel.sh
REUSE_FFMPEG=1 PY_TAG=cp313-cp313 bash scripts/build_manylinux_wheel.sh
```

Output:

```
wheelhouse/codec_video_prep-0.2.5-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
```

## Diagnostics

```bash
codec-video-prep-doctor
```

Checks:
- `cv_reader_fast` C extension can be imported
- Bundled FFmpeg shared libraries are present
- Threading defaults (`slice` for bitcost, 1 thread)

---

## Backward Compatibility

The old import path and CLI names are kept as aliases:

- `compressed_video_preinfer`
- `cv-preinfer`
- `cv-preinfer-doctor`

---

## Requirements

- Python ≥ 3.10
- numpy >= 1.23, < 2.0
- NumPy >= 2.0
- opencv-python >= 4.12
- Pillow
- Patched FFmpeg shared libraries (bundled in the wheel or built from `build_pixel_ffmpeg.sh`)

## Motion scoring and variable token budgets (v0.2.9)

The default remains bitcost scoring with fixed canvases per group. Enable
motion scoring and a clip-wide visual token budget explicitly:

```python
result = run_preinfer_memory(
    "/path/to/video.mp4",
    score_source="bitcost_mv",
    retain_ratio=0.30,
    motion_weight=0.5,
    motion_compensate="median",
    frame_sampling_mode="fps",
    sample_fps=8,
    grouping_mode="fixed",
    group_size=32,
)
```

The ratio applies to unique sampled frames at the prepared spatial resolution,
including full-frame anchors. Each complete `block_size × block_size` patch
block counts as one visual token. The budget is rounded down to whole blocks;
updates compete across all groups, so groups can retain different amounts.
Every nonempty group retains one full-frame anchor. A budget below the anchor
cost raises `ValueError`; increase the ratio or the group length. Unusable
frames can leave the requested budget underfilled; the actual count is reported
in `summary["token_budget"]`.

H.264, HEVC and VP9 export codec prediction vectors on an 8-pixel grid, retaining
both reference lists and fractional-pixel displacement. No optical-flow pass or
residual extraction is performed. For each valid reference, velocity is
`-MV / (current_pts - reference_pts)` in resized pixels per second. Missing
reference timing uses one source-frame period and is counted in
`summary["motion_scoring"]["missing_reference_dt_cells"]`. `median` subtracts
per-frame median velocity to reduce global translation; `none` retains it.
The larger valid reference magnitude represents each cell. Bitcost uses
`log1p(cost)`; both signals use a shared 95th-percentile positive-value scale
across sampled frames and clip to `[0, 1]`. Motion has a scale floor of one
prepared pixel per second. A block's score is the mean of
`(1 - motion_weight) * normalized_bitcost + motion_weight * normalized_motion`.
Grouping continues to use the existing bitcost readiness rules.

Return arrays and source coordinates keep their existing layout. Selected
blocks are packed globally; only the final output is padded to a multiple of
`images_per_group`, with invalid source coordinates `[-1, -1, -1]`. The Aero
restoration interface ignores those slots. Canvas counts no longer describe
individual GOP budgets; use `summary["groups"][i]["selected_tokens"]`.
`retain_ratio` and `target_canvas` cannot be combined.

The CLI accepts the same four new options. Existing training callers that do
not forward new codec arguments can explicitly activate the mode through their
process environment, without changing training code:

```bash
export CODEC_VIDEO_PREP_SCORE_SOURCE=bitcost_mv
export CODEC_VIDEO_PREP_RETAIN_RATIO=0.30
```

These environment settings override the corresponding API/config values. With
neither setting present, existing calls retain the old mode.

The selected-frame native readers accept `export_motion=1` and return an
additional `motion` float32 array of shape `[grid_h, grid_w, 2, 4]`, whose last
axis is `[dx_pixels, dy_pixels, signed_dt_seconds, valid]`. Intra frames have
zero valid references. This is codec prediction motion, not ground-truth object
motion. The array is returned only when requested.

## Bitcost-driven GOP patch budget

`allocate_bitcost_patches(regions, bitcosts, payload_bits)` accepts the complete
frame partitions, native HEVC 4x4 sub-bitcost maps, and the actual video
packet payload bits for one GOP. It merges adjacent same-frame regions sharing
a full edge, prioritizing the lowest summed codec bits per saved token across
the GOP. Old regions are never split. Every region still produces one 32x32
RGB tile; each side is capped at256 by default.

The token floor is `ceil(payload_bits / (32*32*24))`, with at least one region
per frame. Thus token reduction cannot exceed codec byte reduction relative to
raw RGB24 for the identical frames. If the input partition already exceeds
this compression ceiling, the API raises an error; it never silently splits
the old regions. Geometry may prevent reaching the target. The floor is a
numerical budget convention, not a guarantee of equal information or quality.

HEVC sub-bitcost values spatially attribute CABAC stream consumption; they are
not independent encoded bits per pixel. Small negative values can arise from
CTU accounting corrections. Candidate sums are clamped at zero; the budget
uses actual packet bits, including video headers, rather than map sums.

Merges use bitcost alone; no pixel distortion threshold is applied.
The codec merge pipeline excludes I frames, preserving
all of their 32x32 tiles. The allocator also accepts `protected_frames` as
zero-based indices into its input frame list. Protected frames may prevent
reaching the token target; `target_reached` reports this without merging them.

Render the final merged regions and pooled RGB reconstruction:

```bash
python scripts/visualize_codec_merge.py --video /path/to/video.mp4 \
  --output /path/to/new-preview --frames 1024
```

The selection movie overlays every retained region on the sampled source RGB.
The reconstruction movie places each 32x32 pooled tile back into its original
region using nearest-neighbor expansion. It measures the information retained
by pixel pooling; no learned decoder runs in this preview. Full sampled-frame
coverage and the GOP codec-byte ceiling are checked before rendering.

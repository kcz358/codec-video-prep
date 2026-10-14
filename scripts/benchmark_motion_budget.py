"""Measure preprocessing only; run each wheel/mode in a fresh process."""

import argparse
import contextlib
import json
import resource
import time

import numpy as np
from codec_video_prep import run_preinfer_memory

parser = argparse.ArgumentParser()
parser.add_argument("video")
parser.add_argument("--mode", choices=["legacy", "motion_fixed", "bitcost_ratio", "motion_ratio"], default="legacy")
parser.add_argument("--ratio", type=float, default=0.3)
parser.add_argument("--repeats", type=int, default=5)
args = parser.parse_args()
options = dict(frame_sampling_mode="fps", sample_fps=8, patch=16, images_per_group=2,
               grouping_mode="fixed", group_size=32, max_pixels=153664, thread_count=1)
if args.mode in {"motion_fixed", "motion_ratio"}:
    options["score_source"] = "bitcost_mv"
if args.mode in {"bitcost_ratio", "motion_ratio"}:
    options["retain_ratio"] = args.ratio
runs, decode, select = [], [], []
with open('/dev/null', 'w') as sink, contextlib.redirect_stdout(sink):
    for iteration in range(args.repeats + 1):
        start = time.perf_counter()
        result = run_preinfer_memory(args.video, **options)
        elapsed = time.perf_counter() - start
        if iteration:
            runs.append(elapsed)
            decode.append(result.timings["cv_reader_fetch_bitcost"])
            select.append(result.timings["process_groups_make_canvases"])
positions = result.src_patch_positions
valid = positions[positions[:, 0] >= 0]
print(json.dumps({"mode": args.mode, "video": args.video, "repeats": args.repeats,
                  "wall_median_sec": float(np.median(runs)), "wall_range_sec": [min(runs), max(runs)],
                  "decode_median_sec": float(np.median(decode)), "select_median_sec": float(np.median(select)),
                  "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "sampled_frames": len(result.frame_ids), "unique_patches": len(np.unique(valid, axis=0)),
                  "canvases": len(result.canvases_rgb), "token_budget": result.summary.get("token_budget")}, indent=2))

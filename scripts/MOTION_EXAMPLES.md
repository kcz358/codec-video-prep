# Regenerate motion and token budget examples

Generated artifacts are disposable. Source videos, the scripts, and the final
0.2.9 wheel are sufficient to regenerate them. The examples use 8 fps,
16-pixel patches, 2×2 blocks, 32 sampled frames per group, and 30% retention.

Run commands from the codec-video-prep repository with a Python environment
that has the final 0.2.9 wheel installed. Video comparison also needs `ffmpeg`
on PATH. Allocation charts additionally need `matplotlib`.

## Any source video: bitcost versus bitcost + MV

```bash
python scripts/visualize_motion_budget.py /path/to/video.mp4 \
  artifacts/comparison.png \
  --video_output artifacts/comparison.mp4 \
  --ratio 0.3 --seconds 6 14 22 26
```

The PNG has original, bitcost, and bitcost + MV rows. The MP4 has those views
from left to right across all sampled frames. Both selectors use the same
clip-wide token ratio. `--seconds` selects PNG timestamps only; `--ratio`
changes the retained fraction. Omit `--video_output` for a PNG only.

The real examples came from this directory:

```text
/sn-post/kckczhang/data/LLaVA-Video-178K/30_60_s_academic_v0_1/academic_source/Charades/
```

| Video | Content | PNG timestamps (seconds) |
|---|---|---|
| S6MPZ.mp4 | Eating and phone | 6 14 26 30 |
| KRF68.mp4 | Walking and dressing | 6 10 18 26 |
| LI6LV.mp4 | Clothing and small objects | 6 14 26 30 |
| JSUF4.mp4 | Cleaning and drinking | 6 14 22 26 |

## Recreate the three-video allocation chart

Generate metadata and positions from the original videos, then plot them:

```bash
python scripts/generate_token_budget_metadata.py \
  /sn-post/kckczhang/data/LLaVA-Video-178K/30_60_s_academic_v0_1/academic_source/Charades/JSUF4.mp4 \
  /sn-post/kckczhang/data/LLaVA-Video-178K/30_60_s_academic_v0_1/academic_source/Charades/S6MPZ.mp4 \
  /sn-post/kckczhang/data/LLaVA-Video-178K/30_60_s_academic_v0_1/academic_source/Charades/KRF68.mp4 \
  --out_dir artifacts/motion-token-budget
python scripts/visualize_token_allocations.py artifacts/motion-token-budget
python scripts/compare_fixed_variable_budget.py artifacts/motion-token-budget
```

This produces `variable_token_allocations.png`, two corresponding patch panels,
and `fixed_vs_variable_patches.png`. The allocation plot selects the three
sample names above; the fixed-versus-variable panel uses JSUF4. The metadata
generator accepts other source videos as well.
